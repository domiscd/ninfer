#pragma once

#include "models/muse_glimmer/execution/parameters.h"
#include "models/muse_glimmer/program/program.h"
#include "models/muse_glimmer/session/session.h"

namespace ninfer::models::muse_glimmer {

struct RuntimeTypes {
    using ModelDefinition   = muse_glimmer::ModelDefinition;
    using ModelShard        = muse_glimmer::ModelShard;
    using Parameters        = execution::Parameters;
    using Profile           = execution::ModelProfile;
    using Frontend          = muse_glimmer::Frontend;
    using PreparedPrompt    = muse_glimmer::PreparedPrompt;
    using OutputSession     = models::frontend::OutputSession;
    using PublishedOutput   = models::frontend::PublishedOutput;
    using SequencePlan      = ExecutionPlan;
    using SessionPlan       = muse_glimmer::SessionPlan;
    using ExecutionTypes    = muse_glimmer::ExecutionTypes;
    using RankProgram       = muse_glimmer::RankProgram;
    using Session           = muse_glimmer::Session;
    using PreparedSession   = muse_glimmer::PreparedSession;
    using ContextDemand     = muse_glimmer::ContextDemand;
    using ContextAssessment = muse_glimmer::ContextAssessment;
    using ContextReleaseSet = muse_glimmer::ContextReleaseSet;
    using RequestBasePlan   = muse_glimmer::RequestBasePlan;
    using SequenceHandle    = muse_glimmer::SequenceHandle;
    using CheckpointHandle  = muse_glimmer::CheckpointHandle;
    using CheckpointSummary = muse_glimmer::CheckpointSummary;
    using SourceCandidate   = muse_glimmer::SourceCandidate;
    using ResumeState       = muse_glimmer::ResumeState;
    using ExecutionUnit     = muse_glimmer::ExecutionUnit;
    using ExecutionUnitKind = muse_glimmer::ExecutionUnitKind;
    using ContextProgress   = muse_glimmer::ContextProgress;
    using PendingBatch      = muse_glimmer::PendingBatch;
    using PrefillProgress   = muse_glimmer::PrefillProgress;
    using ReplayProgress    = muse_glimmer::ReplayProgress;
    using ControlComplete   = muse_glimmer::ControlComplete;
    using ScoreComplete     = muse_glimmer::ScoreComplete;
    using SessionEvent      = muse_glimmer::SessionEvent;
    using CommitResult      = muse_glimmer::CommitResult;
    using DiscardResult     = muse_glimmer::DiscardResult;
    using FinishResult      = muse_glimmer::FinishResult;
    using AbortResult       = muse_glimmer::AbortResult;
    using CacheSessionKey   = models::frontend::PreparedSessionKey;
};

} // namespace ninfer::models::muse_glimmer
