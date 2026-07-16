//! Core Message type for V2 transactions (native secp256r1 signers).
//!
//! V2 extends the V1 format (SIMD-0385) with a per-signer **algorithm tag**
//! and a **carried key** region so that non-ed25519 keys — whose public key is
//! not a 32-byte Solana address — can be first-class transaction signers.
//! Everything else (config mask, lifetime specifier, instruction encoding,
//! caps) is inherited from V1 unchanged.
//!
//! # Binary Format
//!
//! ```text
//! ┌────────────────────────────────────────────────────────┐
//! │ * LegacyHeader (3 x u8)                                │
//! │                                                        │
//! │ * SignerAlgorithms [u8 x num_required_signatures]      │
//! │                                                        │
//! │ * TransactionConfigMask (u32, little-endian)           │
//! │                                                        │
//! │ * LifetimeSpecifier [u8; 32] (blockhash)               │
//! │                                                        │
//! │ * NumInstructions (u8, max 64)                         │
//! │                                                        │
//! │ * NumAddresses (u8, max 64)                            │
//! │                                                        │
//! │ * Addresses [[u8; 32] x NumAddresses]                  │
//! │                                                        │
//! │ * ConfigValues ([[u8; 4] * variable based on mask])    │
//! │                                                        │
//! │ * WireInstructionHeaders [WireInstructionHeader        │
//! │                            x NumInstructions]          │
//! │                                                        │
//! │ * InstructionPayloads (variable based on headers)      │
//! │    └─ Per NumInstructions:                             │
//! │         +- [u8] account indices                        │
//! │         └─ [u8] instruction data                       │
//! │                                                        │
//! │ * SignerKeys (carried keys, ascending signer index,    │
//! │    only for signers whose algorithm carries a key;     │
//! │    33 bytes per secp256r1 signer, nothing for ed25519) │
//! └────────────────────────────────────────────────────────┘
//! ```
//!
//! The SignerKeys region has no count of its own: its layout is fully
//! determined by `SignerAlgorithms`. For a secp256r1 signer at index `i`, the
//! validator MUST check `SHA256(domain || carried_key) == Addresses[i]` before
//! verifying the signature (address/key binding).

// Re-export for convenient access to the message builder in tests.
#[cfg(test)]
pub use self::tests::MessageBuilder;
#[cfg(feature = "serde")]
use serde_derive::{Deserialize, Serialize};
#[cfg(feature = "frozen-abi")]
use solana_frozen_abi_macro::{AbiExample, StableAbi, StableAbiSample};
#[cfg(feature = "std")]
use std::collections::HashSet;
#[cfg(feature = "wincode")]
use {
    crate::v1::WireInstructionHeader,
    core::{mem::MaybeUninit, slice::from_raw_parts},
    wincode::{
        config::{Config, ConfigCore},
        context,
        io::{Reader, Writer},
        len::SeqLen,
        ReadResult, SchemaRead, SchemaReadContext, SchemaWrite, WriteResult,
    },
};
use {
    crate::{
        compiled_instruction::CompiledInstruction,
        v1::{TransactionConfig, TransactionConfigMask, MAX_HEAP_SIZE, MIN_HEAP_SIZE},
        v2::{
            MessageError, MAX_ADDRESSES, MAX_INSTRUCTIONS, MAX_SIGNATURES, SECP256R1_ALGORITHM_ID,
            SECP256R1_CARRIED_KEY_SIZE,
        },
        MessageHeader,
    },
    alloc::{collections::BTreeSet, vec::Vec},
    core::mem::size_of,
    solana_address::Address,
    solana_hash::Hash,
    solana_sanitize::{Sanitize, SanitizeError},
};

/// Serialized size of the fixed region between the signer algorithms and the
/// addresses of a V2 message.
#[cfg(feature = "wincode")]
const POST_ALGORITHMS_FIXED_SIZE: usize = size_of::<TransactionConfigMask>() // config mask
    + size_of::<Hash>() // lifetime specifier
    + size_of::<u8>() // number of instructions
    + size_of::<u8>(); // number of addresses

/// A V2 transaction message supporting native secp256r1 signers.
///
/// # Important
///
/// This message format does not support bincode binary serialization. Use the
/// provided `serialize` and `deserialize` functions for binary
/// encoding/decoding.
#[cfg_attr(feature = "frozen-abi", derive(AbiExample, StableAbi, StableAbiSample))]
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(rename_all = "camelCase")
)]
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Message {
    /// The message header describing signer/readonly account counts.
    pub header: MessageHeader,

    /// The signature algorithm of each required signer, in signer order.
    ///
    /// Length must equal `header.num_required_signatures`. Values are
    /// [`ED25519_ALGORITHM_ID`] or [`SECP256R1_ALGORITHM_ID`]; all other
    /// values are reserved and fail sanitization.
    pub signer_algorithms: Vec<u8>,

    /// Configuration for transaction parameters.
    pub config: TransactionConfig,

    /// The lifetime specifier (blockhash) that determines when this transaction expires.
    pub lifetime_specifier: Hash,

    /// All account addresses referenced by this message.
    ///
    /// Ordering is identical to V1 (SIMD-0385). For a secp256r1 signer the
    /// address is `SHA256(domain || carried_key)`, a commitment to the key
    /// rather than the key itself.
    pub account_keys: Vec<Address>,

    /// Program instructions to execute.
    pub instructions: Vec<CompiledInstruction>,

    /// Carried public keys for signers whose algorithm requires one, in
    /// ascending signer-index order.
    ///
    /// Contains exactly one 33-byte SEC1 compressed key per secp256r1 signer;
    /// ed25519 signers carry nothing (their address is their key).
    #[cfg_attr(feature = "serde", serde(with = "carried_keys_serde"))]
    pub carried_keys: Vec<[u8; SECP256R1_CARRIED_KEY_SIZE]>,
}

#[cfg(feature = "serde")]
mod carried_keys_serde {
    use {
        super::SECP256R1_CARRIED_KEY_SIZE,
        alloc::vec::Vec,
        serde::{ser::SerializeSeq, Deserialize, Deserializer, Serializer},
    };

    pub fn serialize<S: Serializer>(
        keys: &[[u8; SECP256R1_CARRIED_KEY_SIZE]],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(keys.len()))?;
        for key in keys {
            seq.serialize_element(&key[..])?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<[u8; SECP256R1_CARRIED_KEY_SIZE]>, D::Error> {
        let raw: Vec<Vec<u8>> = Deserialize::deserialize(deserializer)?;
        raw.into_iter()
            .map(|key| {
                <[u8; SECP256R1_CARRIED_KEY_SIZE]>::try_from(key)
                    .map_err(|_| serde::de::Error::custom("carried key must be 33 bytes"))
            })
            .collect()
    }
}

impl Message {
    /// Create a new V2 message.
    pub fn new(
        header: MessageHeader,
        signer_algorithms: Vec<u8>,
        config: TransactionConfig,
        lifetime_specifier: Hash,
        account_keys: Vec<Address>,
        instructions: Vec<CompiledInstruction>,
        carried_keys: Vec<[u8; SECP256R1_CARRIED_KEY_SIZE]>,
    ) -> Self {
        Self {
            header,
            signer_algorithms,
            config,
            lifetime_specifier,
            account_keys,
            instructions,
            carried_keys,
        }
    }

    /// Returns the fee payer address (first account key).
    pub fn fee_payer(&self) -> Option<&Address> {
        self.account_keys.first()
    }

    /// Returns the algorithm tag of the signer at `index`, if it is a signer.
    pub fn signer_algorithm(&self, index: usize) -> Option<u8> {
        self.signer_algorithms.get(index).copied()
    }

    /// Returns the carried public key of the signer at `index`, or `None` if
    /// the index is not a signer or the signer's algorithm does not carry a
    /// key (ed25519).
    pub fn carried_key_for_signer(
        &self,
        index: usize,
    ) -> Option<&[u8; SECP256R1_CARRIED_KEY_SIZE]> {
        if *self.signer_algorithms.get(index)? != SECP256R1_ALGORITHM_ID {
            return None;
        }
        let nth = self.signer_algorithms[..index]
            .iter()
            .filter(|algorithm| **algorithm == SECP256R1_ALGORITHM_ID)
            .count();
        self.carried_keys.get(nth)
    }

    /// Number of signers whose algorithm carries a key (secp256r1 signers).
    pub fn num_carried_keys(&self) -> usize {
        self.signer_algorithms
            .iter()
            .filter(|algorithm| **algorithm == SECP256R1_ALGORITHM_ID)
            .count()
    }

    /// Account keys are ordered with signers first: `[signers..., non-signers...]`.
    /// An index falls in the signer region if it's less than `num_required_signatures`.
    pub fn is_signer(&self, index: usize) -> bool {
        index < usize::from(self.header.num_required_signatures)
    }

    /// Returns true if the account at this index is both a signer and writable.
    pub fn is_signer_writable(&self, index: usize) -> bool {
        if !self.is_signer(index) {
            return false;
        }
        // Within the signer region, the first (num_required_signatures - num_readonly_signed)
        // accounts are writable signers.
        let num_writable_signers = usize::from(self.header.num_required_signatures)
            .saturating_sub(usize::from(self.header.num_readonly_signed_accounts));
        index < num_writable_signers
    }

    /// Returns true if any instruction invokes the account at this index as a program.
    pub fn is_key_called_as_program(&self, key_index: usize) -> bool {
        crate::is_key_called_as_program(&self.instructions, key_index)
    }

    /// Returns `true` if the account at the specified index was requested to be
    /// writable.
    ///
    /// This method should not be used directly.
    #[inline(always)]
    #[cfg(feature = "std")]
    pub(crate) fn is_writable_index(&self, i: usize) -> bool {
        crate::is_writable_index(i, self.header, &self.account_keys)
    }

    /// Returns true if the BPF upgradeable loader is present in the account keys.
    pub fn is_upgradeable_loader_present(&self) -> bool {
        crate::is_upgradeable_loader_present(&self.account_keys)
    }

    /// Returns `true` if the account at the specified index was requested as
    /// writable.
    ///
    /// See `v1::Message::is_maybe_writable` for caveats.
    #[cfg(feature = "std")]
    pub fn is_maybe_writable(
        &self,
        key_index: usize,
        reserved_account_keys: Option<&HashSet<Address>>,
    ) -> bool {
        crate::is_maybe_writable(
            key_index,
            self.header,
            &self.account_keys,
            &self.instructions,
            reserved_account_keys,
        )
    }

    pub fn demote_program_id(&self, i: usize) -> bool {
        crate::is_program_id_write_demoted(i, &self.account_keys, &self.instructions)
    }

    /// Serialize this message with the V2 version prefix byte.
    #[cfg(feature = "wincode")]
    pub fn serialize(&self) -> Vec<u8> {
        wincode::serialize(&(crate::v2::V2_PREFIX, self)).unwrap()
    }

    /// Calculate the serialized size of the message in bytes.
    #[allow(clippy::arithmetic_side_effects)]
    #[inline(always)]
    pub fn size(&self) -> usize {
        size_of::<MessageHeader>()                           // legacy header
            + self.signer_algorithms.len()                   // signer algorithms
            + size_of::<TransactionConfigMask>()             // config mask
            + size_of::<Hash>()                              // lifetime specifier
            + size_of::<u8>()                                // number of instructions
            + size_of::<u8>()                                // number of addresses
            + self.account_keys.len() * size_of::<Address>() // addresses
            + self.config.size()                             // config values
            + self.instructions.len()
                * (
                    size_of::<u8>()
                    + size_of::<u8>()
                    + size_of::<u16>()
                )                                            // instruction headers
            + self
                .instructions
                .iter()
                .map(|ix| {
                    (ix.accounts.len() * size_of::<u8>())
                    + ix.data.len()
                })
                .sum::<usize>()                              // instruction payloads
            + self.carried_keys.len() * SECP256R1_CARRIED_KEY_SIZE // signer keys
    }

    pub fn validate(&self) -> Result<(), MessageError> {
        // `num_required_signatures` <= 12
        if self.header.num_required_signatures > MAX_SIGNATURES {
            return Err(MessageError::TooManySignatures);
        }

        // one algorithm tag per required signer
        if self.signer_algorithms.len() != usize::from(self.header.num_required_signatures) {
            return Err(MessageError::SignerAlgorithmCountMismatch);
        }

        // reserved algorithm tags fail sanitization
        if self
            .signer_algorithms
            .iter()
            .any(|algorithm| *algorithm > SECP256R1_ALGORITHM_ID)
        {
            return Err(MessageError::ReservedSignerAlgorithm);
        }

        // exactly one carried key per secp256r1 signer
        if self.carried_keys.len() != self.num_carried_keys() {
            return Err(MessageError::CarriedKeyCountMismatch);
        }

        // `num_instructions` <= 64
        if self.instructions.len() > MAX_INSTRUCTIONS as usize {
            return Err(MessageError::TooManyInstructions);
        }

        let num_account_keys = self.account_keys.len();

        // `num_addresses` <= 64
        if num_account_keys > MAX_ADDRESSES as usize {
            return Err(MessageError::TooManyAddresses);
        }

        // `num_addresses` >= `num_required_signatures` + `num_readonly_unsigned_accounts`
        let min_accounts = usize::from(self.header.num_required_signatures)
            .saturating_add(usize::from(self.header.num_readonly_unsigned_accounts));

        if num_account_keys < min_accounts {
            return Err(MessageError::NotEnoughAddressesForSignatures);
        }

        // must have at least 1 RW fee-payer (`num_readonly_signed` < `num_required_signatures`)
        if self.header.num_readonly_signed_accounts >= self.header.num_required_signatures {
            return Err(MessageError::ZeroSigners);
        }

        // no duplicate addresses
        let unique_keys: BTreeSet<_> = self.account_keys.iter().collect();
        if unique_keys.len() != num_account_keys {
            return Err(MessageError::DuplicateAddresses);
        }

        // The config mask is regenerated from the typed `TransactionConfig` on
        // serialization, so a malformed mask cannot exist here. Invalid/unknown mask
        // bits only occur in raw wire bytes and are rejected during deserialization.

        // if specified, heap size must be a multiple of 1024 and within valid bounds
        if let Some(heap_size) = self.config.heap_size {
            if !heap_size.is_multiple_of(1024) {
                return Err(MessageError::InvalidHeapSize);
            }

            if !(MIN_HEAP_SIZE..=MAX_HEAP_SIZE).contains(&heap_size) {
                return Err(MessageError::InvalidHeapSize);
            }
        }

        // instruction account indices must be < `num_addresses`
        let max_account_index = num_account_keys
            .checked_sub(1)
            .ok_or(MessageError::NotEnoughAccountKeys)?;

        for instruction in &self.instructions {
            // program id must be in static accounts
            if usize::from(instruction.program_id_index) > max_account_index {
                return Err(MessageError::InvalidInstructionAccountIndex);
            }

            // program cannot be fee payer
            if instruction.program_id_index == 0 {
                return Err(MessageError::InvalidInstructionAccountIndex);
            }

            // instruction accounts count must fit in u8
            if instruction.accounts.len() > u8::MAX as usize {
                return Err(MessageError::InstructionAccountsTooLarge);
            }

            // instruction data length must fit in u16
            if instruction.data.len() > u16::MAX as usize {
                return Err(MessageError::InstructionDataTooLarge);
            }

            // all account indices must be valid
            for &account_index in &instruction.accounts {
                if usize::from(account_index) > max_account_index {
                    return Err(MessageError::InvalidInstructionAccountIndex);
                }
            }
        }

        Ok(())
    }
}

impl Sanitize for Message {
    fn sanitize(&self) -> Result<(), SanitizeError> {
        Ok(self.validate()?)
    }
}

#[cfg(feature = "wincode")]
unsafe impl<C: ConfigCore> SchemaWrite<C> for Message {
    type Src = Self;

    #[inline(always)]
    fn size_of(src: &Self::Src) -> WriteResult<usize> {
        Ok(src.size())
    }

    fn write(mut writer: impl Writer, src: &Self::Src) -> WriteResult<()> {
        // SAFETY: `Message::size()` yields the exact number of bytes to be written.
        let mut writer = unsafe { writer.as_trusted_for(src.size()) }?;
        writer.write(&[
            src.header.num_required_signatures,
            src.header.num_readonly_signed_accounts,
            src.header.num_readonly_unsigned_accounts,
        ])?;
        writer.write(&src.signer_algorithms)?;
        let mask = TransactionConfigMask::from(&src.config).0.to_le_bytes();
        writer.write(&mask)?;
        writer.write(src.lifetime_specifier.as_bytes())?;
        writer.write(&[src.instructions.len() as u8, src.account_keys.len() as u8])?;

        // SAFETY: `Address` is `#[repr(transparent)]` over `[u8; 32]`, so it is safe to
        // treat as bytes.
        #[expect(clippy::arithmetic_side_effects)]
        let account_keys = unsafe {
            from_raw_parts(
                src.account_keys.as_ptr().cast::<u8>(),
                src.account_keys.len() * size_of::<Address>(),
            )
        };
        writer.write(account_keys)?;

        if let Some(value) = src.config.priority_fee {
            writer.write(&value.to_le_bytes())?;
        }
        if let Some(value) = src.config.compute_unit_limit {
            writer.write(&value.to_le_bytes())?;
        }
        if let Some(value) = src.config.loaded_accounts_data_size_limit {
            writer.write(&value.to_le_bytes())?;
        }
        if let Some(value) = src.config.heap_size {
            writer.write(&value.to_le_bytes())?;
        }

        for ix in &src.instructions {
            writer.write(&[ix.program_id_index, ix.accounts.len() as u8])?;
            writer.write(&(ix.data.len() as u16).to_le_bytes())?;
        }

        for ix in &src.instructions {
            writer.write(&ix.accounts)?;
            writer.write(&ix.data)?;
        }

        for carried_key in &src.carried_keys {
            writer.write(carried_key)?;
        }

        writer.finish()?;

        Ok(())
    }
}

#[cfg(feature = "wincode")]
unsafe impl<'de, C: Config> SchemaRead<'de, C> for Message {
    type Dst = Message;

    #[expect(clippy::arithmetic_side_effects)]
    fn read(mut reader: impl Reader<'de>, dst: &mut MaybeUninit<Self::Dst>) -> ReadResult<()> {
        let header = {
            // SAFETY: the following read consumes exactly the 3-byte header.
            let mut reader = unsafe { reader.as_trusted_for(size_of::<MessageHeader>())? };
            <MessageHeader as SchemaRead<C>>::get(reader.by_ref())?
        };

        // Signer algorithms: one byte per required signer, immediately after
        // the header.
        let num_signers = header.num_required_signatures as usize;
        <C::LengthEncoding as SeqLen<C>>::prealloc_check::<u8>(num_signers)?;
        let signer_algorithms = <Vec<u8> as SchemaReadContext<C, context::Len>>::get_with_context(
            context::Len(num_signers),
            reader.by_ref(),
        )?;

        // Reject reserved algorithm tags outright: the size of the SignerKeys
        // region is derived from the tags, so an unknown tag makes the rest of
        // the message unparseable (and support for new tags is added by a
        // newer library release that promotes them to known).
        if signer_algorithms
            .iter()
            .any(|algorithm| *algorithm > SECP256R1_ALGORITHM_ID)
        {
            return Err(wincode::error::invalid_value("invalid signer algorithm"));
        }

        let (lifetime_specifier, config_mask, num_instructions, num_addresses) = {
            // SAFETY: the following reads consume exactly `POST_ALGORITHMS_FIXED_SIZE` bytes.
            // - TransactionConfigMask (4 bytes)
            // - Hash (32 bytes)
            // - num_instructions (1 byte)
            // - num_addresses (1 byte)
            let mut reader = unsafe { reader.as_trusted_for(POST_ALGORITHMS_FIXED_SIZE)? };
            let config_mask = TransactionConfigMask(u32::from_le_bytes(reader.take_array()?));
            let lifetime_specifier = <Hash as SchemaRead<C>>::get(reader.by_ref())?;
            let num_instructions = reader.take_byte()? as usize;
            let num_addresses = reader.take_byte()? as usize;
            (
                lifetime_specifier,
                config_mask,
                num_instructions,
                num_addresses,
            )
        };

        // Reject masks we cannot round-trip (see v1).
        if config_mask.has_unknown_bits() || config_mask.has_invalid_priority_fee_bits() {
            return Err(wincode::error::invalid_value(
                "invalid transaction config mask",
            ));
        }

        <C::LengthEncoding as SeqLen<C>>::prealloc_check::<Address>(num_addresses)?;
        let account_keys = <Vec<Address> as SchemaReadContext<C, context::Len>>::get_with_context(
            context::Len(num_addresses),
            reader.by_ref(),
        )?;

        let mut config = TransactionConfig::empty();
        if config_mask.has_priority_fee() {
            config.priority_fee = Some(u64::from_le_bytes(reader.take_array()?));
        }
        if config_mask.has_compute_unit_limit() {
            config.compute_unit_limit = Some(u32::from_le_bytes(reader.take_array()?));
        }
        if config_mask.has_loaded_accounts_data_size() {
            config.loaded_accounts_data_size_limit = Some(u32::from_le_bytes(reader.take_array()?));
        }
        if config_mask.has_heap_size() {
            config.heap_size = Some(u32::from_le_bytes(reader.take_array()?));
        }

        // SAFETY: see the v1 reader — `take_borrowed` returns a stable borrow of
        // exactly the requested length, and `WireInstructionHeader` is a packed
        // 4-byte POD in wire order.
        let instruction_headers = unsafe {
            from_raw_parts(
                reader
                    .take_borrowed(num_instructions * size_of::<WireInstructionHeader>())?
                    .as_ptr() as *const WireInstructionHeader,
                num_instructions,
            )
        };
        let mut instructions = Vec::with_capacity(num_instructions);
        for header in instruction_headers {
            let program_id_index = header.program_id_index;
            let num_accounts = header.num_accounts as usize;
            let data_len = u16::from_le_bytes(header.data_len) as usize;

            <C::LengthEncoding as SeqLen<C>>::prealloc_check::<u8>(num_accounts)?;
            let accounts = <Vec<u8> as SchemaReadContext<C, context::Len>>::get_with_context(
                context::Len(num_accounts),
                reader.by_ref(),
            )?;
            <C::LengthEncoding as SeqLen<C>>::prealloc_check::<u8>(data_len)?;
            let data = <Vec<u8> as SchemaReadContext<C, context::Len>>::get_with_context(
                context::Len(data_len),
                reader.by_ref(),
            )?;

            instructions.push(CompiledInstruction {
                program_id_index,
                accounts,
                data,
            });
        }

        // Signer keys: sized entirely by the algorithm tags.
        let num_carried_keys = signer_algorithms
            .iter()
            .filter(|algorithm| **algorithm == SECP256R1_ALGORITHM_ID)
            .count();
        let carried_key_bytes =
            reader.take_borrowed(num_carried_keys * SECP256R1_CARRIED_KEY_SIZE)?;
        let carried_keys = carried_key_bytes
            .chunks_exact(SECP256R1_CARRIED_KEY_SIZE)
            .map(|chunk| {
                <[u8; SECP256R1_CARRIED_KEY_SIZE]>::try_from(chunk)
                    .expect("chunks_exact yields exact-size chunks")
            })
            .collect();

        dst.write(Message {
            header,
            signer_algorithms,
            lifetime_specifier,
            config,
            account_keys,
            instructions,
            carried_keys,
        });

        Ok(())
    }
}

/// Deserialize the message from the provided input buffer, returning the message and
/// the number of bytes read.
#[cfg(feature = "wincode")]
#[inline]
pub fn deserialize(input: &[u8]) -> wincode::ReadResult<Message> {
    wincode::deserialize(input)
}

#[cfg(test)]
mod tests {
    use {
        super::*,
        crate::v2::{ED25519_ALGORITHM_ID, V2_PREFIX},
        alloc::vec,
    };

    /// The P-256 generator point G, SEC1 compressed — a fixed valid 33-byte key.
    pub const TEST_CARRIED_KEY: [u8; SECP256R1_CARRIED_KEY_SIZE] = [
        0x03, 0x6B, 0x17, 0xD1, 0xF2, 0xE1, 0x2C, 0x42, 0x47, 0xF8, 0xBC, 0xE6, 0xE5, 0x63, 0xA4,
        0x40, 0xF2, 0x77, 0x03, 0x7D, 0x81, 0x2D, 0xEB, 0x33, 0xA0, 0xF4, 0xA1, 0x39, 0x45, 0xD8,
        0x98, 0xC2, 0x96,
    ];

    /// Builder for constructing V2 messages in tests.
    #[derive(Debug, Clone, Default)]
    pub struct MessageBuilder {
        header: MessageHeader,
        signer_algorithms: Vec<u8>,
        config: TransactionConfig,
        lifetime_specifier: Option<Hash>,
        account_keys: Vec<Address>,
        instructions: Vec<CompiledInstruction>,
        carried_keys: Vec<[u8; SECP256R1_CARRIED_KEY_SIZE]>,
    }

    impl MessageBuilder {
        pub fn new() -> Self {
            Self::default()
        }

        #[must_use]
        pub fn required_signatures(mut self, count: u8) -> Self {
            self.header.num_required_signatures = count;
            self
        }

        #[must_use]
        pub fn readonly_signed_accounts(mut self, count: u8) -> Self {
            self.header.num_readonly_signed_accounts = count;
            self
        }

        #[must_use]
        pub fn readonly_unsigned_accounts(mut self, count: u8) -> Self {
            self.header.num_readonly_unsigned_accounts = count;
            self
        }

        #[must_use]
        pub fn signer_algorithms(mut self, algorithms: Vec<u8>) -> Self {
            self.signer_algorithms = algorithms;
            self
        }

        #[must_use]
        pub fn lifetime_specifier(mut self, hash: Hash) -> Self {
            self.lifetime_specifier = Some(hash);
            self
        }

        #[must_use]
        pub fn priority_fee(mut self, fee: u64) -> Self {
            self.config.priority_fee = Some(fee);
            self
        }

        #[must_use]
        pub fn compute_unit_limit(mut self, limit: u32) -> Self {
            self.config.compute_unit_limit = Some(limit);
            self
        }

        #[must_use]
        pub fn accounts(mut self, keys: Vec<Address>) -> Self {
            self.account_keys = keys;
            self
        }

        #[must_use]
        pub fn instruction(mut self, instruction: CompiledInstruction) -> Self {
            self.instructions.push(instruction);
            self
        }

        #[must_use]
        pub fn carried_key(mut self, key: [u8; SECP256R1_CARRIED_KEY_SIZE]) -> Self {
            self.carried_keys.push(key);
            self
        }

        /// Build the message, validating all constraints.
        pub fn build(self) -> Result<Message, MessageError> {
            let lifetime_specifier = self
                .lifetime_specifier
                .ok_or(MessageError::MissingLifetimeSpecifier)?;

            let message = Message::new(
                self.header,
                self.signer_algorithms,
                self.config,
                lifetime_specifier,
                self.account_keys,
                self.instructions,
                self.carried_keys,
            );

            message.validate()?;

            Ok(message)
        }
    }

    /// A minimal mixed-signers message: signer 0 is secp256r1 (fee payer),
    /// signer 1 is ed25519, account 2 is the program.
    fn mixed_signers_message() -> Message {
        MessageBuilder::new()
            .required_signatures(2)
            .signer_algorithms(vec![SECP256R1_ALGORITHM_ID, ED25519_ALGORITHM_ID])
            .lifetime_specifier(Hash::new_from_array([0xAB; 32]))
            .accounts(vec![
                Address::new_from_array([1u8; 32]), // p256-derived fee payer
                Address::new_from_array([2u8; 32]), // ed25519 signer
                Address::new_from_array([3u8; 32]), // program
            ])
            .instruction(CompiledInstruction {
                program_id_index: 2,
                accounts: vec![0, 1],
                data: vec![0xDE, 0xAD],
            })
            .carried_key(TEST_CARRIED_KEY)
            .build()
            .unwrap()
    }

    #[test]
    fn byte_layout_mixed_signers() {
        let message = mixed_signers_message();
        let bytes = wincode::serialize(&message).unwrap();

        // Build expected bytes manually
        //
        // num_required_signatures
        // num_readonly_signed_accounts
        // num_readonly_unsigned_accounts
        let mut expected = vec![2, 0, 0];
        // SignerAlgorithms: signer 0 = secp256r1, signer 1 = ed25519
        expected.extend_from_slice(&[SECP256R1_ALGORITHM_ID, ED25519_ALGORITHM_ID]);
        expected.extend_from_slice(&0u32.to_le_bytes()); // ConfigMask = 0
        expected.extend_from_slice(&[0xAB; 32]); // LifetimeSpecifier
        expected.push(1); // NumInstructions
        expected.push(3); // NumAddresses
        expected.extend_from_slice(&[1u8; 32]); // p256-derived fee payer
        expected.extend_from_slice(&[2u8; 32]); // ed25519 signer
        expected.extend_from_slice(&[3u8; 32]); // program
                                                // ConfigValues: none
        expected.push(2); // program_id_index
        expected.push(2); // num_accounts
        expected.extend_from_slice(&2u16.to_le_bytes()); // data_len
        expected.extend_from_slice(&[0, 1]); // account indices
        expected.extend_from_slice(&[0xDE, 0xAD]); // data
        expected.extend_from_slice(&TEST_CARRIED_KEY); // SignerKeys
        assert_eq!(bytes, expected);

        // Deserializing the expected bytes yields the original message.
        assert_eq!(deserialize(&expected).unwrap(), message);

        // With the version prefix.
        let serialized = message.serialize();
        assert_eq!(serialized[0], V2_PREFIX);
        assert_eq!(serialized[0], 130);
        assert_eq!(&serialized[1..], bytes.as_slice());
    }

    #[test]
    fn roundtrip_p256_only_signer() {
        let message = MessageBuilder::new()
            .required_signatures(1)
            .signer_algorithms(vec![SECP256R1_ALGORITHM_ID])
            .lifetime_specifier(Hash::new_unique())
            .accounts(vec![Address::new_unique(), Address::new_unique()])
            .instruction(CompiledInstruction {
                program_id_index: 1,
                accounts: vec![0],
                data: vec![1, 2, 3],
            })
            .carried_key(TEST_CARRIED_KEY)
            .build()
            .unwrap();

        let bytes = wincode::serialize(&message).unwrap();
        assert_eq!(deserialize(&bytes).unwrap(), message);
        assert_eq!(message.carried_key_for_signer(0), Some(&TEST_CARRIED_KEY));
        assert_eq!(message.carried_key_for_signer(1), None);
    }

    #[test]
    fn roundtrip_all_ed25519_signers_is_legal() {
        // A V2 message with zero non-ed25519 signers is legal (design pin).
        let message = MessageBuilder::new()
            .required_signatures(2)
            .signer_algorithms(vec![ED25519_ALGORITHM_ID, ED25519_ALGORITHM_ID])
            .lifetime_specifier(Hash::new_unique())
            .accounts(vec![
                Address::new_unique(),
                Address::new_unique(),
                Address::new_unique(),
            ])
            .instruction(CompiledInstruction {
                program_id_index: 2,
                accounts: vec![0, 1],
                data: vec![],
            })
            .build()
            .unwrap();

        assert!(message.sanitize().is_ok());
        assert_eq!(message.num_carried_keys(), 0);
        let bytes = wincode::serialize(&message).unwrap();
        assert_eq!(deserialize(&bytes).unwrap(), message);
    }

    #[test]
    fn roundtrip_with_config_values() {
        let message = MessageBuilder::new()
            .required_signatures(1)
            .signer_algorithms(vec![SECP256R1_ALGORITHM_ID])
            .lifetime_specifier(Hash::new_unique())
            .accounts(vec![Address::new_unique(), Address::new_unique()])
            .priority_fee(1000)
            .compute_unit_limit(200_000)
            .instruction(CompiledInstruction {
                program_id_index: 1,
                accounts: vec![0],
                data: vec![],
            })
            .carried_key(TEST_CARRIED_KEY)
            .build()
            .unwrap();

        let bytes = wincode::serialize(&message).unwrap();
        let parsed = deserialize(&bytes).unwrap();
        assert_eq!(parsed, message);
        assert_eq!(parsed.config, message.config);
    }

    #[test]
    fn size_matches_serialized_length() {
        for message in [
            mixed_signers_message(),
            MessageBuilder::new()
                .required_signatures(1)
                .signer_algorithms(vec![ED25519_ALGORITHM_ID])
                .lifetime_specifier(Hash::new_unique())
                .accounts(vec![Address::new_unique()])
                .build()
                .unwrap(),
        ] {
            assert_eq!(message.size(), wincode::serialize(&message).unwrap().len());
        }
    }

    #[test]
    fn sanitize_rejects_reserved_algorithm_tags() {
        for reserved_tag in [2u8, 3, 128, 255] {
            let mut message = mixed_signers_message();
            message.signer_algorithms[1] = reserved_tag;
            assert_eq!(
                message.validate(),
                Err(MessageError::ReservedSignerAlgorithm)
            );
        }
    }

    #[test]
    fn deserialize_rejects_reserved_algorithm_tags() {
        let message = mixed_signers_message();
        let mut bytes = wincode::serialize(&message).unwrap();
        // SignerAlgorithms live immediately after the 3-byte header.
        bytes[3] = 2;
        assert!(deserialize(&bytes).is_err());
        bytes[3] = 255;
        assert!(deserialize(&bytes).is_err());
    }

    #[test]
    fn sanitize_rejects_algorithm_count_mismatch() {
        let mut message = mixed_signers_message();
        message.signer_algorithms.push(ED25519_ALGORITHM_ID);
        assert_eq!(
            message.validate(),
            Err(MessageError::SignerAlgorithmCountMismatch)
        );

        let mut message = mixed_signers_message();
        message.signer_algorithms.pop();
        assert_eq!(
            message.validate(),
            Err(MessageError::SignerAlgorithmCountMismatch)
        );
    }

    #[test]
    fn sanitize_rejects_carried_key_count_mismatch() {
        // Missing key for a secp256r1 signer.
        let mut message = mixed_signers_message();
        message.carried_keys.clear();
        assert_eq!(
            message.validate(),
            Err(MessageError::CarriedKeyCountMismatch)
        );

        // Extra key with no secp256r1 signer to claim it.
        let mut message = mixed_signers_message();
        message.carried_keys.push(TEST_CARRIED_KEY);
        assert_eq!(
            message.validate(),
            Err(MessageError::CarriedKeyCountMismatch)
        );
    }

    #[test]
    fn sanitize_rejects_zero_signers() {
        let mut message = mixed_signers_message();
        message.header.num_required_signatures = 0;
        message.signer_algorithms.clear();
        message.carried_keys.clear();
        assert_eq!(message.sanitize(), Err(SanitizeError::InvalidValue));
    }

    #[test]
    fn carried_key_lookup_is_positional() {
        // signers: [ed25519, secp256r1, secp256r1]
        let key_a = TEST_CARRIED_KEY;
        let mut key_b = TEST_CARRIED_KEY;
        key_b[0] = 0x02;

        let message = MessageBuilder::new()
            .required_signatures(3)
            .signer_algorithms(vec![
                ED25519_ALGORITHM_ID,
                SECP256R1_ALGORITHM_ID,
                SECP256R1_ALGORITHM_ID,
            ])
            .lifetime_specifier(Hash::new_unique())
            .accounts(vec![
                Address::new_unique(),
                Address::new_unique(),
                Address::new_unique(),
                Address::new_unique(),
            ])
            .instruction(CompiledInstruction {
                program_id_index: 3,
                accounts: vec![0, 1, 2],
                data: vec![],
            })
            .carried_key(key_a)
            .carried_key(key_b)
            .build()
            .unwrap();

        assert_eq!(message.signer_algorithm(0), Some(ED25519_ALGORITHM_ID));
        assert_eq!(message.carried_key_for_signer(0), None);
        assert_eq!(message.carried_key_for_signer(1), Some(&key_a));
        assert_eq!(message.carried_key_for_signer(2), Some(&key_b));
        assert_eq!(message.carried_key_for_signer(3), None);

        let bytes = wincode::serialize(&message).unwrap();
        assert_eq!(deserialize(&bytes).unwrap(), message);
    }

    #[test]
    fn carried_key_size_matches_secp256r1_program() {
        assert_eq!(
            SECP256R1_CARRIED_KEY_SIZE,
            solana_secp256r1_program::COMPRESSED_PUBKEY_SERIALIZED_SIZE
        );
    }
}
