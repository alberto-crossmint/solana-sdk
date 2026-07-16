use crate::MESSAGE_VERSION_PREFIX;

#[cfg(feature = "std")]
mod cached;
mod error;
mod message;

// V2 inherits V1's caps and instruction encoding (SIMD-0385) unchanged.
#[cfg(feature = "std")]
pub use cached::*;
pub use {
    crate::v1::{
        WireInstructionHeader, MAX_ADDRESSES, MAX_INSTRUCTIONS, MAX_SIGNATURES,
        MAX_TRANSACTION_SIZE, SIGNATURE_SIZE,
    },
    error::*,
    message::*,
};

/// Version byte for V2 messages (decimal 130).
pub const V2_PREFIX: u8 = MESSAGE_VERSION_PREFIX | 2;

/// Signer algorithm identifier for ed25519 signers.
///
/// The signer's address is its 32-byte verifying key; no key is carried.
pub const ED25519_ALGORITHM_ID: u8 = 0;

/// Signer algorithm identifier for secp256r1 (P-256, ECDSA over SHA-256)
/// signers.
///
/// The signer's address is `SHA256(domain || compressed_key)`; the 33-byte
/// SEC1 compressed public key is carried in the message.
pub const SECP256R1_ALGORITHM_ID: u8 = 1;

/// Size in bytes of the carried public key of a secp256r1 signer (SEC1
/// compressed point).
///
/// This must equal `solana_secp256r1_program::COMPRESSED_PUBKEY_SERIALIZED_SIZE`
/// (cross-checked by a test; not imported to keep this crate's dependency
/// surface unchanged).
pub const SECP256R1_CARRIED_KEY_SIZE: usize = 33;
