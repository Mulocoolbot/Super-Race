pub mod driver_policy;
pub mod mlp;
pub mod reward;
pub mod surrogate;

pub use driver_policy::{DriverPolicy, DriverScratch};
pub use mlp::{
    compute_canonical_payload_sha256, DenseLayer, MlpActivation, MlpNetwork, MlpScratch, ModelFile,
    MAX_HIDDEN_WIDTH, MODEL_SCHEMA_VERSION,
};
pub use reward::{
    compute_step_reward, f1_points_for_rank, RewardInput, RewardOutput, RewardPrevState,
    F1_POINTS_TABLE, KAPPA_CORNER, REWARD_DT, STALL_GRACE_TICKS, STALL_TRUNCATE_TICKS, V_REF_MPS,
};
pub use surrogate::{
    encode_surrogate_features, SurrogateModel, SurrogatePrediction, SurrogateScratch,
    SURROGATE_IN_DIM, SURROGATE_OUT_DIM,
};
