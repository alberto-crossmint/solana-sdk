//! Per-signer, algorithm-aware transaction signature verification.
//!
//! Legacy, V0 and V1 transactions verify every signature as ed25519 against
//! the same-index static account key. V2 transactions carry a per-signer
//! algorithm tag: ed25519 signers verify exactly as before, while secp256r1
//! signers verify by (a) locating the signer's carried 33-byte compressed key,
//! (b) checking the address/key binding
//! `derive_signer_address(key) == static_account_keys[i]`, and (c) verifying
//! the 64-byte low-S ECDSA signature over SHA256(message bytes).

use {
    solana_address::Address,
    solana_message::v2::{self, ED25519_ALGORITHM_ID, SECP256R1_ALGORITHM_ID},
    solana_signature::Signature,
};

/// Verifies the signature at signer `index` against the message bytes.
///
/// `v2_message` is `Some` only for V2 messages; `None` means the implicit
/// all-ed25519 rule of legacy/v0/v1 applies. Fails closed: a missing carried
/// key, a reserved algorithm tag, or an index without a tag all verify as
/// `false`.
pub(crate) fn verify_signature_for_signer(
    v2_message: Option<&v2::Message>,
    index: usize,
    signature: &Signature,
    pubkey: &Address,
    message_bytes: &[u8],
) -> bool {
    let Some(message) = v2_message else {
        return signature.verify(pubkey.as_ref(), message_bytes);
    };
    match message.signer_algorithm(index) {
        Some(ED25519_ALGORITHM_ID) => signature.verify(pubkey.as_ref(), message_bytes),
        Some(SECP256R1_ALGORITHM_ID) => {
            verify_secp256r1_signer(message, index, signature, pubkey, message_bytes)
        }
        // Reserved tag or no tag for this index (possible only before
        // sanitization): fail closed.
        _ => false,
    }
}

fn verify_secp256r1_signer(
    message: &v2::Message,
    index: usize,
    signature: &Signature,
    pubkey: &Address,
    message_bytes: &[u8],
) -> bool {
    let Some(carried_key) = message.carried_key_for_signer(index) else {
        return false;
    };
    // Address/key binding: the carried key must hash to the claimed account
    // key, otherwise any valid key/signature pair could authorize any address.
    if solana_secp256r1_program::derive_signer_address(carried_key) != pubkey.to_bytes() {
        return false;
    }

    #[cfg(all(not(target_arch = "wasm32"), not(target_os = "solana")))]
    {
        let signature: &[u8; solana_secp256r1_program::SIGNATURE_SERIALIZED_SIZE] = signature
            .as_ref()
            .try_into()
            .expect("signatures are 64 bytes");
        solana_secp256r1_program::verify_signature(signature, carried_key, message_bytes).is_ok()
    }
    #[cfg(any(target_arch = "wasm32", target_os = "solana"))]
    {
        // secp256r1 verification (OpenSSL) is unavailable on this target;
        // fail closed rather than accept unverified signatures.
        let _ = (signature, message_bytes);
        false
    }
}
