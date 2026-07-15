//! A concrete [`Signer`] for native secp256r1 (P-256) transaction signers.
//!
//! Unlike ed25519 — where the 32-byte verifying key *is* the Solana address —
//! a compressed secp256r1 public key is 33 bytes and has no 32-byte form, so
//! a native secp256r1 signer is addressed by a hash commitment to its key:
//! `SHA256(SECP256R1_SIGNER_ADDRESS_DOMAIN || compressed_pubkey)`.
//!
//! Consequently [`Signer::pubkey`] returns the **derived address**, not the
//! verification key. The verification key is unrecoverable from the address:
//! transactions authorizing a secp256r1 signer must carry the full 33-byte
//! compressed key (see [`Secp256r1Keypair::compressed_pubkey`]) so the
//! verifier can check the address/key binding before verifying the signature.
//!
//! Signatures produced by [`Signer::sign_message`] are 64-byte `r || s`
//! ECDSA-over-SHA256 signatures, low-S normalized as the native-signer
//! consensus rules (and the secp256r1 precompile) require.
//!
//! This crate is host-only (OpenSSL): it targets test infrastructure and
//! off-chain clients, mirroring `solana_secp256r1_program::sign_message`.

use {
    openssl::{
        bn::BigNumContext,
        ec::{EcGroup, EcKey, PointConversionForm},
        nid::Nid,
        pkey::Private,
    },
    solana_address::Address,
    solana_secp256r1_program::{
        derive_signer_address, sign_message, COMPRESSED_PUBKEY_SERIALIZED_SIZE,
    },
    solana_signature::Signature,
    solana_signer::{Signer, SignerError},
};

/// A secp256r1 (P-256) keypair acting as a native Solana transaction signer.
pub struct Secp256r1Keypair(EcKey<Private>);

impl Secp256r1Keypair {
    /// Generates a new random secp256r1 keypair.
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        let group = p256_group();
        Self(EcKey::generate(&group).expect("secp256r1 keypair generation"))
    }

    /// Recovers a keypair from a DER-encoded private key
    /// (the encoding `solana_secp256r1_program::sign_message` consumes).
    pub fn from_der(der: &[u8]) -> Result<Self, Box<dyn core::error::Error>> {
        let key = EcKey::private_key_from_der(der)?;
        if key.group().curve_name() != Some(Nid::X9_62_PRIME256V1) {
            return Err("private key must be on the secp256r1 curve".into());
        }
        key.check_key()?;
        Ok(Self(key))
    }

    /// Returns the DER encoding of the private key.
    pub fn to_der(&self) -> Result<Vec<u8>, Box<dyn core::error::Error>> {
        Ok(self.0.private_key_to_der()?)
    }

    /// The 33-byte SEC1 compressed public key — the verification key that a
    /// transaction must carry for this signer.
    pub fn compressed_pubkey(&self) -> [u8; COMPRESSED_PUBKEY_SERIALIZED_SIZE] {
        let group = p256_group();
        let mut ctx = BigNumContext::new().expect("bignum context");
        self.0
            .public_key()
            .to_bytes(&group, PointConversionForm::COMPRESSED, &mut ctx)
            .expect("compressed point encoding")
            .try_into()
            .expect("compressed secp256r1 points are 33 bytes")
    }

    /// The derived 32-byte Solana address of this signer:
    /// `SHA256(SECP256R1_SIGNER_ADDRESS_DOMAIN || compressed_pubkey)`.
    pub fn derived_address(&self) -> Address {
        Address::new_from_array(derive_signer_address(&self.compressed_pubkey()))
    }
}

fn p256_group() -> EcGroup {
    EcGroup::from_curve_name(Nid::X9_62_PRIME256V1).expect("secp256r1 curve group")
}

impl Signer for Secp256r1Keypair {
    /// The signer's **derived address** (a hash commitment to the key), not
    /// the verification key itself.
    fn try_pubkey(&self) -> Result<Address, SignerError> {
        Ok(self.derived_address())
    }

    /// A 64-byte low-S ECDSA-over-SHA256 signature in the same wire slot an
    /// ed25519 signature occupies.
    fn try_sign_message(&self, message: &[u8]) -> Result<Signature, SignerError> {
        let der = self
            .0
            .private_key_to_der()
            .map_err(|e| SignerError::Custom(e.to_string()))?;
        let signature =
            sign_message(message, &der).map_err(|e| SignerError::Custom(e.to_string()))?;
        Ok(Signature::from(signature))
    }

    fn is_interactive(&self) -> bool {
        false
    }
}

impl<T> PartialEq<T> for Secp256r1Keypair
where
    T: Signer,
{
    fn eq(&self, other: &T) -> bool {
        self.derived_address() == other.pubkey()
    }
}

#[cfg(test)]
mod tests {
    use {super::*, solana_secp256r1_program::verify_signature};

    #[test]
    fn test_pubkey_is_derived_address() {
        let keypair = Secp256r1Keypair::new();
        assert_eq!(keypair.pubkey(), keypair.derived_address());
        assert_eq!(
            keypair.pubkey().to_bytes(),
            derive_signer_address(&keypair.compressed_pubkey())
        );
        // The address is a commitment, not the key: it cannot equal any
        // 32-byte slice of the 33-byte compressed key.
        assert_ne!(
            keypair.pubkey().to_bytes(),
            keypair.compressed_pubkey()[1..]
        );
    }

    #[test]
    fn test_sign_and_verify_roundtrip() {
        let keypair = Secp256r1Keypair::new();
        let message = b"native secp256r1 signer";
        let signature = keypair.sign_message(message);

        assert_eq!(
            verify_signature(&signature.into(), &keypair.compressed_pubkey(), message),
            Ok(())
        );
        assert!(verify_signature(
            &signature.into(),
            &keypair.compressed_pubkey(),
            b"a different message"
        )
        .is_err());
    }

    #[test]
    fn test_signatures_are_low_s() {
        use {
            openssl::bn::BigNum,
            solana_secp256r1_program::{FIELD_SIZE, SECP256R1_HALF_ORDER},
        };
        let keypair = Secp256r1Keypair::new();
        let half_order = BigNum::from_slice(&SECP256R1_HALF_ORDER).unwrap();
        for i in 0..8u8 {
            let signature = keypair.sign_message(&[i]);
            let s = BigNum::from_slice(&signature.as_ref()[FIELD_SIZE..]).unwrap();
            assert!(s <= half_order);
        }
    }

    #[test]
    fn test_der_roundtrip_preserves_identity() {
        let keypair = Secp256r1Keypair::new();
        let recovered = Secp256r1Keypair::from_der(&keypair.to_der().unwrap()).unwrap();
        assert_eq!(keypair.pubkey(), recovered.pubkey());
        assert_eq!(keypair.compressed_pubkey(), recovered.compressed_pubkey());
    }

    #[test]
    fn test_distinct_keypairs_have_distinct_addresses() {
        assert_ne!(
            Secp256r1Keypair::new().pubkey(),
            Secp256r1Keypair::new().pubkey()
        );
    }

    #[test]
    fn test_from_der_rejects_non_p256_keys() {
        // An ed25519-unrelated curve: secp256k1.
        let group = EcGroup::from_curve_name(Nid::SECP256K1).unwrap();
        let other_curve = EcKey::generate(&group).unwrap();
        assert!(Secp256r1Keypair::from_der(&other_curve.private_key_to_der().unwrap()).is_err());
    }
}
