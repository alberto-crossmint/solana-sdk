//! Instructions for the
//! [secp256r1 native program](https://docs.solana.com/developing/runtime-facilities/programs#secp256r1-program)
//!
//! Note on Signature Malleability:
//! This precompile requires low-S values in signatures (s <= half_curve_order) to prevent signature malleability.
//! Signature malleability means that for a valid signature (r,s), (r, order-s) is also valid for the
//! same message and public key.
//!
//! This property can be problematic for developers who assume each signature is unique. Without enforcing
//! low-S values, the same message and key can produce two different valid signatures, potentially breaking
//! replay protection schemes that rely on signature uniqueness.
#![cfg_attr(docsrs, feature(doc_cfg))]
use bytemuck::{Pod, Zeroable};
pub use solana_sdk_ids::secp256r1_program::{check_id, id, ID};

#[derive(Default, Debug, Copy, Clone, Zeroable, Pod, Eq, PartialEq)]
#[repr(C)]
pub struct Secp256r1SignatureOffsets {
    /// Offset to compact secp256r1 signature of 64 bytes
    pub signature_offset: u16,

    /// Instruction index where the signature can be found
    pub signature_instruction_index: u16,

    /// Offset to compressed public key of 33 bytes
    pub public_key_offset: u16,

    /// Instruction index where the public key can be found
    pub public_key_instruction_index: u16,

    /// Offset to the start of message data
    pub message_data_offset: u16,

    /// Size of message data in bytes
    pub message_data_size: u16,

    /// Instruction index where the message data can be found
    pub message_instruction_index: u16,
}

pub const COMPRESSED_PUBKEY_SERIALIZED_SIZE: usize = 33;
pub const SIGNATURE_SERIALIZED_SIZE: usize = 64;
pub const SIGNATURE_OFFSETS_SERIALIZED_SIZE: usize = 14;
pub const SIGNATURE_OFFSETS_START: usize = 2;
pub const DATA_START: usize = SIGNATURE_OFFSETS_SERIALIZED_SIZE + SIGNATURE_OFFSETS_START;

// Field size in bytes
pub const FIELD_SIZE: usize = 32;

// Order as defined in SEC2: 2.7.2 Recommended Parameters secp256r1
pub const SECP256R1_ORDER: [u8; FIELD_SIZE] = [
    0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xBC, 0xE6, 0xFA, 0xAD, 0xA7, 0x17, 0x9E, 0x84, 0xF3, 0xB9, 0xCA, 0xC2, 0xFC, 0x63, 0x25, 0x51,
];

// Computed SECP256R1_ORDER - 1
pub const SECP256R1_ORDER_MINUS_ONE: [u8; FIELD_SIZE] = [
    0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xBC, 0xE6, 0xFA, 0xAD, 0xA7, 0x17, 0x9E, 0x84, 0xF3, 0xB9, 0xCA, 0xC2, 0xFC, 0x63, 0x25, 0x50,
];

// Computed half order
pub const SECP256R1_HALF_ORDER: [u8; FIELD_SIZE] = [
    0x7F, 0xFF, 0xFF, 0xFF, 0x80, 0x00, 0x00, 0x00, 0x7F, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xDE, 0x73, 0x7D, 0x56, 0xD3, 0x8B, 0xCF, 0x42, 0x79, 0xDC, 0xE5, 0x61, 0x7E, 0x31, 0x92, 0xA8,
];

/// Domain tag for deriving the Solana address of a native secp256r1 signer.
///
/// Fixes the address-derivation preimage space so a derived secp256r1 signer
/// address can never collide with a Program Derived Address (hashed with the
/// `"ProgramDerivedAddress"` marker) or with any bare-key hashing scheme.
pub const SECP256R1_SIGNER_ADDRESS_DOMAIN: &[u8] = b"solana/secp256r1-signer:v1";

/// Derives the 32-byte Solana address of a native secp256r1 signer:
/// `SHA256(SECP256R1_SIGNER_ADDRESS_DOMAIN || compressed_pubkey)`.
///
/// A compressed secp256r1 public key is 33 bytes and has no 32-byte form, so
/// it cannot itself be an address. The address is a one-way commitment to the
/// key: the key is unrecoverable from it, and a transaction authorizing the
/// address must carry the full compressed key so the verifier can check
/// `derive_signer_address(key) == address` before verifying the signature.
pub fn derive_signer_address(
    compressed_pubkey: &[u8; COMPRESSED_PUBKEY_SERIALIZED_SIZE],
) -> [u8; 32] {
    solana_sha256_hasher::hashv(&[SECP256R1_SIGNER_ADDRESS_DOMAIN, compressed_pubkey]).to_bytes()
}

/// Errors produced by native secp256r1 signature verification.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Secp256r1VerifyError {
    /// The signature is out of range (incl. high-S), malformed, or does not
    /// verify over the message.
    InvalidSignature,
    /// The public key does not decode to a valid point on the curve.
    InvalidPublicKey,
}

impl core::fmt::Display for Secp256r1VerifyError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidSignature => f.write_str("invalid secp256r1 signature"),
            Self::InvalidPublicKey => f.write_str("invalid secp256r1 public key"),
        }
    }
}

impl core::error::Error for Secp256r1VerifyError {}

#[cfg(all(not(target_arch = "wasm32"), not(target_os = "solana")))]
mod target_arch {
    use {
        crate::{
            Secp256r1SignatureOffsets, Secp256r1VerifyError, COMPRESSED_PUBKEY_SERIALIZED_SIZE,
            DATA_START, FIELD_SIZE, SECP256R1_HALF_ORDER, SECP256R1_ORDER,
            SECP256R1_ORDER_MINUS_ONE, SIGNATURE_SERIALIZED_SIZE,
        },
        bytemuck::bytes_of,
        openssl::{
            bn::{BigNum, BigNumContext},
            ec::{EcGroup, EcKey, EcPoint},
            ecdsa::EcdsaSig,
            nid::Nid,
            pkey::PKey,
            sign::{Signer, Verifier},
        },
        solana_instruction::Instruction,
    };

    pub fn sign_message(
        message: &[u8],
        priv_key_bytes_der: &[u8],
    ) -> Result<[u8; SIGNATURE_SERIALIZED_SIZE], Box<dyn core::error::Error>> {
        let signing_key = EcKey::private_key_from_der(priv_key_bytes_der)?;
        if signing_key.group().curve_name() != Some(Nid::X9_62_PRIME256V1) {
            return Err(("Signing key must be on the secp256r1 curve".to_string()).into());
        }

        let signing_key_pkey = PKey::from_ec_key(signing_key)?;

        let mut signer = Signer::new(openssl::hash::MessageDigest::sha256(), &signing_key_pkey)?;
        signer.update(message)?;
        let signature = signer.sign_to_vec()?;

        let ecdsa_sig = EcdsaSig::from_der(&signature)?;
        let r = ecdsa_sig.r().to_vec();
        let s = ecdsa_sig.s().to_vec();
        let mut signature = [0u8; SIGNATURE_SERIALIZED_SIZE];

        // Incase of an r or s value of 31 bytes we need to pad it to 32 bytes
        let mut padded_r = [0u8; FIELD_SIZE];
        let mut padded_s = [0u8; FIELD_SIZE];
        padded_r[FIELD_SIZE.saturating_sub(r.len())..].copy_from_slice(&r);
        padded_s[FIELD_SIZE.saturating_sub(s.len())..].copy_from_slice(&s);

        signature[..FIELD_SIZE].copy_from_slice(&padded_r);
        signature[FIELD_SIZE..].copy_from_slice(&padded_s);

        // Check if s > half_order, if so, compute s = order - s
        let s_bignum = BigNum::from_slice(&s)?;
        let half_order = BigNum::from_slice(&SECP256R1_HALF_ORDER)?;
        let order = BigNum::from_slice(&SECP256R1_ORDER)?;
        if s_bignum > half_order {
            let mut new_s = BigNum::new()?;
            new_s.checked_sub(&order, &s_bignum)?;
            let new_s_bytes = new_s.to_vec();

            // Incase the new s value is 31 bytes we need to pad it to 32 bytes
            let mut new_padded_s = [0u8; FIELD_SIZE];
            new_padded_s[FIELD_SIZE.saturating_sub(new_s_bytes.len())..]
                .copy_from_slice(&new_s_bytes);

            signature[FIELD_SIZE..].copy_from_slice(&new_padded_s);
        }
        Ok(signature)
    }

    pub fn new_secp256r1_instruction_with_signature(
        message: &[u8],
        signature: &[u8; SIGNATURE_SERIALIZED_SIZE],
        pubkey: &[u8; COMPRESSED_PUBKEY_SERIALIZED_SIZE],
    ) -> Instruction {
        let mut instruction_data = Vec::with_capacity(
            DATA_START
                .saturating_add(SIGNATURE_SERIALIZED_SIZE)
                .saturating_add(COMPRESSED_PUBKEY_SERIALIZED_SIZE)
                .saturating_add(message.len()),
        );

        let num_signatures: u8 = 1;
        let public_key_offset = DATA_START;
        let signature_offset = public_key_offset.saturating_add(COMPRESSED_PUBKEY_SERIALIZED_SIZE);
        let message_data_offset = signature_offset.saturating_add(SIGNATURE_SERIALIZED_SIZE);

        instruction_data.extend_from_slice(bytes_of(&[num_signatures, 0]));

        let offsets = Secp256r1SignatureOffsets {
            signature_offset: signature_offset as u16,
            signature_instruction_index: u16::MAX,
            public_key_offset: public_key_offset as u16,
            public_key_instruction_index: u16::MAX,
            message_data_offset: message_data_offset as u16,
            message_data_size: message.len() as u16,
            message_instruction_index: u16::MAX,
        };

        instruction_data.extend_from_slice(bytes_of(&offsets));
        instruction_data.extend_from_slice(pubkey);
        instruction_data.extend_from_slice(signature);
        instruction_data.extend_from_slice(message);

        Instruction {
            program_id: crate::id(),
            accounts: vec![],
            data: instruction_data,
        }
    }

    /// Reusable verifier for individual secp256r1 (P-256) signatures.
    ///
    /// Hoists the curve group and range constants so a batch of verifications
    /// pays their construction once. `verify_one` implements the canonical
    /// per-signature rules — `1 <= r <= n-1`, `1 <= s <= n/2` (mandatory
    /// low-S), point validity, ECDSA over SHA256(message) — identical to the
    /// secp256r1 precompile's checks and shared by transaction-level
    /// secp256r1 signer verification.
    pub struct Secp256r1Verifier {
        half_order: BigNum,
        order_minus_one: BigNum,
        one: BigNum,
        group: EcGroup,
        ctx: BigNumContext,
    }

    impl Secp256r1Verifier {
        pub fn new() -> Result<Self, Secp256r1VerifyError> {
            Ok(Self {
                half_order: BigNum::from_slice(&SECP256R1_HALF_ORDER)
                    .map_err(|_| Secp256r1VerifyError::InvalidSignature)?,
                order_minus_one: BigNum::from_slice(&SECP256R1_ORDER_MINUS_ONE)
                    .map_err(|_| Secp256r1VerifyError::InvalidSignature)?,
                one: BigNum::from_u32(1).map_err(|_| Secp256r1VerifyError::InvalidSignature)?,
                group: EcGroup::from_curve_name(Nid::X9_62_PRIME256V1)
                    .map_err(|_| Secp256r1VerifyError::InvalidSignature)?,
                ctx: BigNumContext::new().map_err(|_| Secp256r1VerifyError::InvalidSignature)?,
            })
        }

        pub fn verify_one(
            &mut self,
            signature: &[u8; SIGNATURE_SERIALIZED_SIZE],
            pubkey: &[u8; COMPRESSED_PUBKEY_SERIALIZED_SIZE],
            message: &[u8],
        ) -> Result<(), Secp256r1VerifyError> {
            let r_bignum = BigNum::from_slice(&signature[..FIELD_SIZE])
                .map_err(|_| Secp256r1VerifyError::InvalidSignature)?;
            let s_bignum = BigNum::from_slice(&signature[FIELD_SIZE..])
                .map_err(|_| Secp256r1VerifyError::InvalidSignature)?;

            // Check that the signature is generally in range
            let within_range = r_bignum >= self.one
                && r_bignum <= self.order_minus_one
                && s_bignum >= self.one
                && s_bignum <= self.half_order;

            if !within_range {
                return Err(Secp256r1VerifyError::InvalidSignature);
            }

            // Create an ECDSA signature object from the ASN.1 integers
            let ecdsa_sig = EcdsaSig::from_private_components(r_bignum, s_bignum)
                .and_then(|sig| sig.to_der())
                .map_err(|_| Secp256r1VerifyError::InvalidSignature)?;

            let public_key_point = EcPoint::from_bytes(&self.group, pubkey, &mut self.ctx)
                .map_err(|_| Secp256r1VerifyError::InvalidPublicKey)?;
            let public_key = EcKey::from_public_key(&self.group, &public_key_point)
                .map_err(|_| Secp256r1VerifyError::InvalidPublicKey)?;
            let public_key_as_pkey = PKey::from_ec_key(public_key)
                .map_err(|_| Secp256r1VerifyError::InvalidPublicKey)?;

            let mut verifier =
                Verifier::new(openssl::hash::MessageDigest::sha256(), &public_key_as_pkey)
                    .map_err(|_| Secp256r1VerifyError::InvalidSignature)?;
            verifier
                .update(message)
                .map_err(|_| Secp256r1VerifyError::InvalidSignature)?;

            if !verifier
                .verify(&ecdsa_sig)
                .map_err(|_| Secp256r1VerifyError::InvalidSignature)?
            {
                return Err(Secp256r1VerifyError::InvalidSignature);
            }
            Ok(())
        }
    }

    /// Verifies a single native secp256r1 signature: canonical range / low-S
    /// checks, point validity, then ECDSA over SHA256(message).
    pub fn verify_signature(
        signature: &[u8; SIGNATURE_SERIALIZED_SIZE],
        pubkey: &[u8; COMPRESSED_PUBKEY_SERIALIZED_SIZE],
        message: &[u8],
    ) -> Result<(), Secp256r1VerifyError> {
        Secp256r1Verifier::new()?.verify_one(signature, pubkey, message)
    }
}

#[cfg(all(not(target_arch = "wasm32"), not(target_os = "solana")))]
pub use self::target_arch::*;

#[cfg(test)]
mod tests {
    use {
        super::*,
        openssl::{
            bn::{BigNum, BigNumContext},
            ec::{EcGroup, EcKey, PointConversionForm},
            nid::Nid,
        },
    };

    struct TestKey {
        key: EcKey<openssl::pkey::Private>,
    }

    impl TestKey {
        fn new() -> Self {
            let group = EcGroup::from_curve_name(Nid::X9_62_PRIME256V1).unwrap();
            Self {
                key: EcKey::generate(&group).unwrap(),
            }
        }

        fn compressed_pubkey(&self) -> [u8; COMPRESSED_PUBKEY_SERIALIZED_SIZE] {
            let group = EcGroup::from_curve_name(Nid::X9_62_PRIME256V1).unwrap();
            let mut ctx = BigNumContext::new().unwrap();
            self.key
                .public_key()
                .to_bytes(&group, PointConversionForm::COMPRESSED, &mut ctx)
                .unwrap()
                .try_into()
                .unwrap()
        }

        fn sign(&self, message: &[u8]) -> [u8; SIGNATURE_SERIALIZED_SIZE] {
            sign_message(message, &self.key.private_key_to_der().unwrap()).unwrap()
        }
    }

    #[test]
    fn test_verify_signature_roundtrip() {
        let key = TestKey::new();
        let message = b"native secp256r1 signer";
        let signature = key.sign(message);

        assert_eq!(
            verify_signature(&signature, &key.compressed_pubkey(), message),
            Ok(())
        );
        assert_eq!(
            verify_signature(&signature, &key.compressed_pubkey(), b"other message"),
            Err(Secp256r1VerifyError::InvalidSignature)
        );
    }

    #[test]
    fn test_verify_signature_rejects_high_s() {
        let key = TestKey::new();
        let message = b"malleability";
        let signature = key.sign(message);

        // sign_message normalizes to low-S...
        let s = BigNum::from_slice(&signature[FIELD_SIZE..]).unwrap();
        let half_order = BigNum::from_slice(&SECP256R1_HALF_ORDER).unwrap();
        assert!(s <= half_order);

        // ...so the malleated sibling (r, order - s) must be rejected.
        let order = BigNum::from_slice(&SECP256R1_ORDER).unwrap();
        let mut high_s = BigNum::new().unwrap();
        high_s.checked_sub(&order, &s).unwrap();
        let mut malleated = signature;
        malleated[FIELD_SIZE..].copy_from_slice(&high_s.to_vec_padded(FIELD_SIZE as i32).unwrap());

        assert_eq!(
            verify_signature(&malleated, &key.compressed_pubkey(), message),
            Err(Secp256r1VerifyError::InvalidSignature)
        );
    }

    #[test]
    fn test_verify_signature_rejects_out_of_range_scalars() {
        let key = TestKey::new();
        let message = b"range";
        let signature = key.sign(message);
        let pubkey = key.compressed_pubkey();
        let mut verifier = Secp256r1Verifier::new().unwrap();

        // r = 0
        let mut bad = signature;
        bad[..FIELD_SIZE].fill(0);
        assert_eq!(
            verifier.verify_one(&bad, &pubkey, message),
            Err(Secp256r1VerifyError::InvalidSignature)
        );

        // s = 0
        let mut bad = signature;
        bad[FIELD_SIZE..].fill(0);
        assert_eq!(
            verifier.verify_one(&bad, &pubkey, message),
            Err(Secp256r1VerifyError::InvalidSignature)
        );

        // r = order
        let mut bad = signature;
        bad[..FIELD_SIZE].copy_from_slice(&SECP256R1_ORDER);
        assert_eq!(
            verifier.verify_one(&bad, &pubkey, message),
            Err(Secp256r1VerifyError::InvalidSignature)
        );

        // s = order
        let mut bad = signature;
        bad[FIELD_SIZE..].copy_from_slice(&SECP256R1_ORDER);
        assert_eq!(
            verifier.verify_one(&bad, &pubkey, message),
            Err(Secp256r1VerifyError::InvalidSignature)
        );
    }

    #[test]
    fn test_verify_signature_rejects_invalid_point() {
        let key = TestKey::new();
        let message = b"point validity";
        let signature = key.sign(message);

        // An x coordinate off the curve (all 0xFF cannot be a valid field
        // element for a compressed point).
        let mut bad_key = [0xFFu8; COMPRESSED_PUBKEY_SERIALIZED_SIZE];
        bad_key[0] = 0x02;
        assert_eq!(
            verify_signature(&signature, &bad_key, message),
            Err(Secp256r1VerifyError::InvalidPublicKey)
        );

        // An invalid SEC1 prefix byte.
        let mut bad_prefix = key.compressed_pubkey();
        bad_prefix[0] = 0x05;
        assert_eq!(
            verify_signature(&signature, &bad_prefix, message),
            Err(Secp256r1VerifyError::InvalidPublicKey)
        );
    }

    #[test]
    fn test_derive_signer_address_vector() {
        // Fixed vector: the P-256 generator point G (SEC1 compressed).
        // expected = SHA256(b"solana/secp256r1-signer:v1" || key)
        let key: [u8; COMPRESSED_PUBKEY_SERIALIZED_SIZE] = [
            0x03, 0x6B, 0x17, 0xD1, 0xF2, 0xE1, 0x2C, 0x42, 0x47, 0xF8, 0xBC, 0xE6, 0xE5, 0x63,
            0xA4, 0x40, 0xF2, 0x77, 0x03, 0x7D, 0x81, 0x2D, 0xEB, 0x33, 0xA0, 0xF4, 0xA1, 0x39,
            0x45, 0xD8, 0x98, 0xC2, 0x96,
        ];
        let expected: [u8; 32] = [
            0xB4, 0xC9, 0xA6, 0x2C, 0xD2, 0x0F, 0xA5, 0x1F, 0xC8, 0xEF, 0x1D, 0x64, 0x67, 0x3E,
            0x28, 0x7C, 0x69, 0x54, 0x97, 0x7C, 0x32, 0x09, 0x52, 0x93, 0x69, 0xFD, 0xAF, 0x96,
            0x25, 0xCC, 0x02, 0x8E,
        ];
        assert_eq!(derive_signer_address(&key), expected);
    }

    #[test]
    fn test_derive_signer_address_is_deterministic_and_domain_separated() {
        let key = TestKey::new().compressed_pubkey();

        // Deterministic.
        assert_eq!(derive_signer_address(&key), derive_signer_address(&key));

        // Distinct keys yield distinct addresses.
        assert_ne!(
            derive_signer_address(&key),
            derive_signer_address(&TestKey::new().compressed_pubkey())
        );

        // Domain separation: differs from a bare-key hash and from a
        // PDA-marker-domain hash of the same key.
        let bare = solana_sha256_hasher::hashv(&[&key]).to_bytes();
        let pda_domain = solana_sha256_hasher::hashv(&[b"ProgramDerivedAddress", &key]).to_bytes();
        assert_ne!(derive_signer_address(&key), bare);
        assert_ne!(derive_signer_address(&key), pda_domain);
    }
}
