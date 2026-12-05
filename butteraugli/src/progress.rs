//! Scale-scoped reporting. Units are actual input channel rows, not an estimate
//! of total kernel cost. Only leaf handles count; parents only own their plan.
use how_far::{AsStopReason, Complete, Outcome, PhaseSpec, Pulse, Stages, Total};

pub(crate) fn specs(height: usize) -> [PhaseSpec<'static>; 2] {
    [
        PhaseSpec::new("full scale", 2, Total::Exact(3 * height as u64)).units("channel rows"),
        PhaseSpec::new("half scale", 1, Total::Exact(3 * height.div_ceil(2) as u64))
            .units("channel rows"),
    ]
}

/// Sequential stages only allocate a phase plan when reporting is enabled.
/// The bypass forwards the original pulse, including its borrowed stop policy.
pub(crate) struct Sequential<'a> {
    pulse: &'a dyn Pulse,
    stages: Option<Stages<'a>>,
}

impl<'a> Sequential<'a> {
    pub(crate) fn new(pulse: &'a dyn Pulse, parts: &[PhaseSpec<'_>]) -> Self {
        Self {
            pulse,
            stages: pulse.may_report().then(|| Stages::new(pulse, parts)),
        }
    }

    pub(crate) fn run<T, E: AsStopReason>(
        &mut self,
        work: impl FnOnce(&dyn Pulse) -> Result<T, E>,
    ) -> Result<T, E> {
        match &mut self.stages {
            Some(stages) => stages.run(work),
            None => work(self.pulse),
        }
    }

    #[cfg(feature = "zenpsy")]
    pub(crate) fn run_classified<T, E>(
        &mut self,
        is_stop: impl FnOnce(&E) -> bool,
        work: impl FnOnce(&dyn Pulse) -> Result<T, E>,
    ) -> Result<T, E> {
        match &mut self.stages {
            Some(stages) => stages.run_classified(is_stop, work),
            None => work(self.pulse),
        }
    }
}

impl Complete for Sequential<'_> {
    fn complete_as(self, outcome: Outcome) {
        if let Some(stages) = self.stages {
            stages.complete_as(outcome);
        }
    }
}

/// Retain both branch results so callers can recycle the successful branch on
/// cancellation of its sibling. Complete each observed scale with its own result.
pub(crate) fn join_scales<A: Send, B: Send, E: AsStopReason + Send>(
    pulse: &dyn Pulse,
    height: usize,
    has_half: bool,
    full: impl FnOnce(&dyn Pulse) -> Result<A, E> + Send,
    half: impl FnOnce(&dyn Pulse) -> Result<Option<B>, E> + Send,
) -> (Result<A, E>, Result<Option<B>, E>) {
    if !pulse.may_report() {
        return crate::diff::maybe_join(|| full(pulse), || half(pulse));
    }
    let mut stages = Stages::new(pulse, &[PhaseSpec::new("scales", 1, Total::Unknown)]);
    let stage = stages.begin_next();
    let parts = specs(height);
    let (full_child, half_child) = if has_half {
        let [full, half] = stage.fork(parts);
        (full, Some(half))
    } else {
        let [full] = stage.fork([parts[0]]);
        (full, None)
    };
    let results = crate::diff::maybe_join(
        || {
            let result = full(&full_child);
            full_child.complete(result)
        },
        || match half_child {
            Some(child) => {
                let result = half(&child);
                child.complete(result)
            }
            None => half(&how_far::NoPulse),
        },
    );
    let outcome = match (&results.0, &results.1) {
        (Err(e), _) | (_, Err(e)) => {
            if e.as_stop_reason().is_some() {
                Outcome::Cancelled
            } else {
                Outcome::Failed
            }
        }
        _ => Outcome::Succeeded,
    };
    stage.complete_as(outcome);
    stages.complete_as(outcome);
    results
}
