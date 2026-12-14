//! Standalone request lifecycle finite state machine.

use core::fmt;

/// Explicit lifecycle states for a single inference request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RequestState {
    Queued,
    Admitted,
    Prefilling,
    Decoding,
    Preempted,
    Finished,
    Cancelled,
    Rejected,
}

impl RequestState {
    /// Returns `true` if no further transitions can occur from this state.
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Finished | Self::Cancelled | Self::Rejected)
    }
}

/// Transition triggers accepted by [`RequestFSM`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FsmEvent {
    Admit,
    Reject,
    StartPrefill,
    StartDecode,
    Preempt,
    Requeue,
    Finish,
    Cancel,
}

/// Error returned when an illegal FSM transition is attempted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsmError {
    InvalidTransition { from: RequestState, event: FsmEvent },
}

impl fmt::Display for FsmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTransition { from, event } => {
                write!(f, "invalid FSM transition from {from:?} on event {event:?}")
            }
        }
    }
}

impl std::error::Error for FsmError {}

/// Pure, allocation-free state machine guarding request lifecycle transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestFSM {
    state: RequestState,
}

impl Default for RequestFSM {
    fn default() -> Self {
        Self::new()
    }
}

impl RequestFSM {
    /// Creates a new FSM initialized in [`RequestState::Queued`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: RequestState::Queued,
        }
    }

    /// Returns the current lifecycle state.
    #[must_use]
    pub const fn state(&self) -> RequestState {
        self.state
    }

    /// Returns `true` if the request has reached a terminal state.
    #[must_use]
    pub const fn is_terminal(&self) -> bool {
        self.state.is_terminal()
    }

    /// Attempts a state transition, returning the new state or leaving state unchanged on error.
    pub fn transition(&mut self, event: FsmEvent) -> Result<RequestState, FsmError> {
        let next = match (self.state, event) {
            (RequestState::Queued, FsmEvent::Admit) => RequestState::Admitted,
            (RequestState::Queued, FsmEvent::Reject) => RequestState::Rejected,
            (RequestState::Queued, FsmEvent::Cancel) => RequestState::Cancelled,

            (RequestState::Admitted, FsmEvent::StartPrefill) => RequestState::Prefilling,
            (RequestState::Admitted, FsmEvent::Cancel) => RequestState::Cancelled,

            (RequestState::Prefilling, FsmEvent::StartDecode) => RequestState::Decoding,
            (RequestState::Prefilling, FsmEvent::Preempt) => RequestState::Preempted,
            (RequestState::Prefilling, FsmEvent::Finish) => RequestState::Finished,
            (RequestState::Prefilling, FsmEvent::Cancel) => RequestState::Cancelled,

            (RequestState::Decoding, FsmEvent::Preempt) => RequestState::Preempted,
            (RequestState::Decoding, FsmEvent::Finish) => RequestState::Finished,
            (RequestState::Decoding, FsmEvent::Cancel) => RequestState::Cancelled,

            (RequestState::Preempted, FsmEvent::Requeue) => RequestState::Queued,
            (RequestState::Preempted, FsmEvent::Cancel) => RequestState::Cancelled,

            (from, ev) => {
                return Err(FsmError::InvalidTransition { from, event: ev });
            }
        };
        self.state = next;
        Ok(next)
    }
}
