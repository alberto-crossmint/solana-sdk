use solana_sanitize::SanitizeError;

/// Errors that can occur when working with V2 messages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MessageError {
    /// Number of carried keys does not match the number of signers whose
    /// algorithm requires one.
    CarriedKeyCountMismatch,
    /// Duplicate addresses found in the message.
    DuplicateAddresses,
    /// Instruction has too many accounts (> 255).
    InstructionAccountsTooLarge,
    /// Instruction data is too large (> 65535 bytes).
    InstructionDataTooLarge,
    /// Heap size is not a multiple of 1024 or out of bounds.
    InvalidHeapSize,
    /// Instruction account index is out of bounds.
    InvalidInstructionAccountIndex,
    /// Lifetime specifier (blockhash) is required.
    MissingLifetimeSpecifier,
    /// Not enough account keys provided.
    NotEnoughAccountKeys,
    /// Not enough addresses for the number of required signatures.
    NotEnoughAddressesForSignatures,
    /// A signer's algorithm tag is a reserved (unknown) value.
    ReservedSignerAlgorithm,
    /// Number of signer algorithm tags does not match
    /// `num_required_signatures`.
    SignerAlgorithmCountMismatch,
    /// Too many addresses (> 64).
    TooManyAddresses,
    /// Too many instructions (> 64).
    TooManyInstructions,
    /// Too many signatures (> 12).
    TooManySignatures,
    /// Must have at least one signer (fee payer).
    ZeroSigners,
}

impl core::fmt::Display for MessageError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::CarriedKeyCountMismatch => {
                write!(f, "carried key count does not match signer algorithms")
            }
            Self::DuplicateAddresses => write!(f, "duplicate addresses found in message"),
            Self::InstructionAccountsTooLarge => {
                write!(f, "instruction has too many accounts (max 255)")
            }
            Self::InstructionDataTooLarge => {
                write!(f, "instruction data too large (max 65535 bytes)")
            }
            Self::InvalidHeapSize => write!(f, "heap size must be a multiple of 1024"),
            Self::InvalidInstructionAccountIndex => {
                write!(f, "instruction account index out of bounds")
            }
            Self::MissingLifetimeSpecifier => {
                write!(f, "lifetime specifier (blockhash) is required")
            }
            Self::NotEnoughAccountKeys => write!(f, "not enough account keys provided"),
            Self::NotEnoughAddressesForSignatures => {
                write!(f, "not enough addresses for required signatures")
            }
            Self::ReservedSignerAlgorithm => {
                write!(f, "signer algorithm tag is a reserved value")
            }
            Self::SignerAlgorithmCountMismatch => write!(
                f,
                "signer algorithm count does not match num_required_signatures"
            ),
            Self::TooManyAddresses => write!(f, "too many addresses (max 64)"),
            Self::TooManyInstructions => write!(f, "too many instructions (max 64)"),
            Self::TooManySignatures => write!(f, "too many signatures (max 12)"),
            Self::ZeroSigners => write!(f, "must have at least one signer (fee payer)"),
        }
    }
}

impl core::error::Error for MessageError {}

impl From<MessageError> for SanitizeError {
    fn from(err: MessageError) -> Self {
        match err {
            MessageError::CarriedKeyCountMismatch
            | MessageError::DuplicateAddresses
            | MessageError::InstructionAccountsTooLarge
            | MessageError::InstructionDataTooLarge
            | MessageError::InvalidHeapSize
            | MessageError::MissingLifetimeSpecifier
            | MessageError::NotEnoughAccountKeys
            | MessageError::ReservedSignerAlgorithm
            | MessageError::SignerAlgorithmCountMismatch
            | MessageError::ZeroSigners => SanitizeError::InvalidValue,
            MessageError::InvalidInstructionAccountIndex
            | MessageError::NotEnoughAddressesForSignatures
            | MessageError::TooManyAddresses
            | MessageError::TooManyInstructions
            | MessageError::TooManySignatures => SanitizeError::IndexOutOfBounds,
        }
    }
}
