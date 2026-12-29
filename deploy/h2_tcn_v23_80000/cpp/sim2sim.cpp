#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>
#include <onnxruntime_cxx_api.h>
#include <contact_estimation/contact_estimator_config.h>
#include <inekf_estimator/h2_inekf_estimator.h>
#include <state_estimation/inekf/inekf_config.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <csignal>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
    volatile std::sig_atomic_t stop_requested = 0;

    void RequestStop(int) {
        stop_requested = 1;
    }

    constexpr int kJoints              = 29;
    constexpr int kFrameDim            = 84;
    constexpr int kLegacyObservationDim = 1194;
    constexpr int kRealObsObservationDim = 1154;
    constexpr int kHistory             = 10;

    struct Motion {
        uint32_t length{};
        float fps{};
        std::string name;
        std::vector<std::array<float, kFrameDim>> frames;
    };

    struct Args {
        std::string model;
        std::string policy;
        std::string motion;
        std::string contact_config;
        std::string inekf_config;
        std::string aux_calibration;
        std::string obs_csv;
        int max_steps       = -1;
        double sim_dt       = 0.005;
        bool headless       = false;
        bool loop           = false;
        bool realtime       = true;
        bool explicit_pd    = false;
        std::string ref_viz = "both";
        std::array<double, 3> ref_offset{0.0, 1.2, 0.0};
        std::array<double, 3> skeleton_offset{0.0, -1.2, 0.0};
    };

    std::vector<float> CsvFloats(const std::string& text) {
        std::vector<float> values;
        size_t begin = 0;
        while (begin < text.size()) {
            const size_t end = text.find(',', begin);
            values.push_back(std::stof(text.substr(begin, end - begin)));
            if (end == std::string::npos) {
                break;
            }

            begin = end + 1;
        }

        return values;
    }

    std::vector<std::string> CsvStrings(const std::string& text) {
        std::vector<std::string> values;
        size_t begin = 0;
        while (begin < text.size()) {
            const size_t end = text.find(',', begin);
            values.push_back(text.substr(begin, end - begin));
            if (end == std::string::npos) {
                break;
            }

            begin = end + 1;
        }

        return values;
    }

    float ExactH2ActionScale(const std::string& name) {
        if (name.find("ankle_roll") != std::string::npos) {
            return 0.11875f;
        }

        if (name.find("ankle_pitch") != std::string::npos) {
            return 0.4125f;
        }

        if (name.find("hip_") != std::string::npos || name.find("knee") != std::string::npos) {
            return 0.45f;
        }

        if (name.find("waist_") != std::string::npos) {
            return 0.2f;
        }

        if (name.find("wrist_pitch") != std::string::npos || name.find("wrist_yaw") != std::string::npos) {
            return 0.3125f;
        }

        if (name.find("shoulder_") != std::string::npos || name.find("elbow") != std::string::npos ||
            name.find("wrist_roll") != std::string::npos) {
            return 0.3375f;
        }

        throw std::runtime_error("Unexpected H2 joint in policy metadata: " + name);
    }

    Motion LoadMotion(const std::string& path) {
        std::ifstream input(path, std::ios::binary);
        if (!input) {
            throw std::runtime_error("Cannot open motion: " + path);
        }

        std::array<char, 8> magic{};
        uint32_t version   = 0;
        uint32_t name_size = 0;
        Motion motion;
        input.read(magic.data(), magic.size());
        input.read(reinterpret_cast<char*>(&version), sizeof(version));
        input.read(reinterpret_cast<char*>(&motion.length), sizeof(motion.length));
        input.read(reinterpret_cast<char*>(&motion.fps), sizeof(motion.fps));
        input.read(reinterpret_cast<char*>(&name_size), sizeof(name_size));
        if (std::string(magic.data(), magic.size()) != "RGMTREF1" || version != 1 || motion.length < 2 ||
            std::abs(motion.fps - 50.0f) > 0.01f) {
            throw std::runtime_error("Invalid RGMT motion header");
        }

        motion.name.resize(name_size);
        input.read(motion.name.data(), name_size);
        motion.frames.resize(motion.length);
        input.read(reinterpret_cast<char*>(motion.frames.data()),
                   static_cast<std::streamsize>(motion.frames.size() * sizeof(motion.frames[0])));
        if (!input) {
            throw std::runtime_error("Truncated RGMT motion: " + path);
        }

        return motion;
    }

    Args ParseArgs(int argc, char** argv) {
        Args args;
        for (int i = 1; i < argc; ++i) {
            const std::string key = argv[i];
            auto value            = [&]() -> std::string {
                if (++i >= argc) {
                    throw std::runtime_error("Missing value after " + key);
                }

                return argv[i];
            };
            if (key == "--model") {
                args.model = value();
            } else if (key == "--policy") {
                args.policy = value();
            } else if (key == "--motion") {
                args.motion = value();
            } else if (key == "--contact-config") {
                args.contact_config = value();
            } else if (key == "--inekf-config") {
                args.inekf_config = value();
            } else if (key == "--aux-calibration") {
                args.aux_calibration = value();
            } else if (key == "--obs-csv") {
                args.obs_csv = value();
            } else if (key == "--max-steps") {
                args.max_steps = std::stoi(value());
            } else if (key == "--sim-dt") {
                args.sim_dt = std::stod(value());
            } else if (key == "--headless") {
                args.headless = true;
            } else if (key == "--loop") {
                args.loop = true;
            } else if (key == "--no-realtime") {
                args.realtime = false;
            } else if (key == "--explicit-pd") {
                args.explicit_pd = true;
            } else if (key == "--ref-viz") {
                args.ref_viz = value();
            } else if (key == "--ref-offset") {
                for (double& item : args.ref_offset) {
                    item = std::stod(value());
                }

            } else if (key == "--skeleton-offset") {
                for (double& item : args.skeleton_offset) {
                    item = std::stod(value());
                }

            } else {
                throw std::runtime_error("Unknown argument: " + key);
            }
        }

        if (args.model.empty() || args.policy.empty() || args.motion.empty()) {
            throw std::runtime_error("Required: --model XML --policy ONNX --motion RGMT_BINARY");
        }

        if (args.ref_viz != "mesh" && args.ref_viz != "skeleton" && args.ref_viz != "both") {
            throw std::runtime_error("--ref-viz must be mesh, skeleton, or both");
        }

        return args;
    }

    class AuxNoise {
       public:
        AuxNoise(const std::string& path, double control_dt) : rng_(42) {
            std::ifstream input(path);
            if (!input) {
                throw std::runtime_error("Cannot open H2 auxiliary calibration: " + path);
            }

            nlohmann::json config;
            input >> config;
            if (config.at("schema_version") != "h2_real_obs_aux_noise_v1" ||
                std::abs(config.at("control_dt_s").get<double>() - control_dt) > 1.0e-6) {
                throw std::runtime_error("H2 auxiliary calibration schema or control_dt mismatch");
            }

            velocity_std_ = config.at("velocity_noise_std_mps").get<std::array<double, 3>>();
            velocity_bias_max_ = config.at("velocity_bias_max_mps").get<std::array<double, 3>>();
            yaw_std_ = config.at("yaw_noise_std_rad").get<double>();
            yaw_bias_max_ = config.at("yaw_bias_max_rad").get<double>();
            const double correlation_time = config.at("correlation_time_s").get<double>();
            rho_ = correlation_time > 0.0 ? std::exp(-control_dt / correlation_time) : 0.0;
            delay_range_ = config.at("delay_frames").get<std::array<int, 2>>();
            whole_dropout_probability_ = config.at("whole_episode_dropout_probability").get<double>();
            segment_dropout_probability_ = config.at("segment_dropout_probability").get<double>();
            segment_frames_ = config.at("segment_dropout_frames").get<std::array<int, 2>>();
            invalid_value_ = config.at("invalid_value").get<std::array<float, 6>>();
            if (correlation_time < 0.0 || delay_range_[0] < 0 || delay_range_[1] < delay_range_[0] ||
                segment_frames_[0] < 1 || segment_frames_[1] < segment_frames_[0] ||
                whole_dropout_probability_ < 0.0 || whole_dropout_probability_ > 1.0 ||
                segment_dropout_probability_ < 0.0 || segment_dropout_probability_ > 1.0 ||
                yaw_std_ < 0.0 || yaw_bias_max_ < 0.0) {
                throw std::runtime_error("Invalid H2 auxiliary calibration values");
            }

            for (int axis = 0; axis < 3; ++axis) {
                if (velocity_std_[axis] < 0.0 || velocity_bias_max_[axis] < 0.0) {
                    throw std::runtime_error("Invalid H2 auxiliary velocity calibration");
                }
            }
        }

        void Reset(int episode_length) {
            history_.clear();
            velocity_noise_.fill(0.0);
            yaw_noise_ = 0.0;
            for (int axis = 0; axis < 3; ++axis) {
                velocity_bias_[axis] = Uniform(-velocity_bias_max_[axis], velocity_bias_max_[axis]);
            }

            yaw_bias_ = Uniform(-yaw_bias_max_, yaw_bias_max_);
            delay_ = std::uniform_int_distribution<int>(delay_range_[0], delay_range_[1])(rng_);
            whole_dropout_ = Uniform(0.0, 1.0) < whole_dropout_probability_;
            segment_start_ = -1;
            if (Uniform(0.0, 1.0) < segment_dropout_probability_) {
                const int duration = std::uniform_int_distribution<int>(segment_frames_[0], segment_frames_[1])(rng_);
                segment_start_ = std::uniform_int_distribution<int>(0, std::max(0, episode_length - duration))(rng_);
                segment_end_ = segment_start_ + duration;
            }
        }

        std::array<float, 6> Apply(int step, const Eigen::Vector3d& velocity, double yaw_error, bool healthy) {
            const std::array<double, 4> raw{velocity.x(), velocity.y(), velocity.z(), yaw_error};
            history_.push_front(raw);
            while (static_cast<int>(history_.size()) > delay_range_[1] + 1) {
                history_.pop_back();
            }

            const auto& delayed = history_[std::min(delay_, static_cast<int>(history_.size()) - 1)];
            const double innovation_scale = std::sqrt(std::max(0.0, 1.0 - rho_ * rho_));
            std::array<float, 6> result{};
            for (int axis = 0; axis < 3; ++axis) {
                velocity_noise_[axis] = rho_ * velocity_noise_[axis] + innovation_scale * Normal() * velocity_std_[axis];
                result[axis] = static_cast<float>(delayed[axis] + velocity_bias_[axis] + velocity_noise_[axis]);
            }

            yaw_noise_ = rho_ * yaw_noise_ + innovation_scale * Normal() * yaw_std_;
            const double noisy_yaw = delayed[3] + yaw_bias_ + yaw_noise_;
            result[3] = static_cast<float>(std::sin(noisy_yaw));
            result[4] = static_cast<float>(std::cos(noisy_yaw));
            result[5] = 1.0f;
            if (!healthy || whole_dropout_ || (step >= segment_start_ && step < segment_end_)) {
                return invalid_value_;
            }

            return result;
        }

       private:
        double Uniform(double low, double high) {
            return std::uniform_real_distribution<double>(low, high)(rng_);
        }

        double Normal() {
            return std::normal_distribution<double>(0.0, 1.0)(rng_);
        }

        std::mt19937 rng_;
        std::array<double, 3> velocity_std_{};
        std::array<double, 3> velocity_bias_max_{};
        std::array<double, 3> velocity_bias_{};
        std::array<double, 3> velocity_noise_{};
        std::array<int, 2> delay_range_{};
        std::array<int, 2> segment_frames_{};
        std::array<float, 6> invalid_value_{};
        std::deque<std::array<double, 4>> history_;
        double yaw_std_ = 0.0;
        double yaw_bias_max_ = 0.0;
        double yaw_bias_ = 0.0;
        double yaw_noise_ = 0.0;
        double rho_ = 0.0;
        double whole_dropout_probability_ = 0.0;
        double segment_dropout_probability_ = 0.0;
        int delay_ = 0;
        int segment_start_ = -1;
        int segment_end_ = -1;
        bool whole_dropout_ = false;
    };

    class Policy {
       public:
        explicit Policy(const std::string& path)
            : env_(ORT_LOGGING_LEVEL_WARNING, "h2_tcn_sim2sim"), options_(), session_(nullptr) {
            options_.SetIntraOpNumThreads(1);
            options_.SetInterOpNumThreads(1);
            session_          = Ort::Session(env_, path.c_str(), options_);
            auto input_shape  = session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
            auto output_shape = session_.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
            if (input_shape.size() != 2 || input_shape[0] != 1 ||
                output_shape != std::vector<int64_t>{1, kJoints}) {
                throw std::runtime_error("Unexpected TCN ONNX input/output shape");
            }

            observation_dim_ = static_cast<int>(input_shape[1]);

            Ort::AllocatorWithDefaultOptions allocator;
            input_name_         = session_.GetInputNameAllocated(0, allocator).get();
            output_name_        = session_.GetOutputNameAllocated(0, allocator).get();
            const auto metadata = session_.GetModelMetadata();
            auto lookup         = [&](const char* key) {
                auto value = metadata.LookupCustomMetadataMapAllocated(key, allocator);
                if (!value) {
                    throw std::runtime_error(std::string("Missing ONNX metadata: ") + key);
                }

                return std::string(value.get());
            };
            auto optional = [&](const char* key) {
                auto value = metadata.LookupCustomMetadataMapAllocated(key, allocator);
                return value ? std::string(value.get()) : std::string{};
            };
            const std::string schema = optional("observation_schema_version");
            if (!schema.empty() && schema != "h2_real_obs_v1") {
                throw std::runtime_error("Unsupported H2 observation schema: " + schema);
            }

            real_obs_ = schema == "h2_real_obs_v1";
            const int expected_observation_dim =
                real_obs_ ? kRealObsObservationDim : kLegacyObservationDim;
            if (observation_dim_ != expected_observation_dim) {
                throw std::runtime_error("ONNX input shape does not match its H2 observation schema");
            }

            joint_names_  = CsvStrings(lookup("joint_names"));
            default_q_    = CsvFloats(lookup("default_joint_pos"));
            action_scale_ = CsvFloats(lookup("action_scale"));
            const std::string action_clip = lookup("action_clip");
            if (action_clip == "none") {
                action_clip_ = std::numeric_limits<float>::max();
            } else {
                action_clip_ = std::stof(action_clip);
                if (!std::isfinite(action_clip_) || action_clip_ <= 0.0f) {
                    throw std::runtime_error("ONNX action_clip must be positive or 'none'");
                }

            }

            kp_           = CsvFloats(lookup("joint_stiffness"));
            kd_           = CsvFloats(lookup("joint_damping"));
            const std::string input_layout = lookup("actor_input_layout");
            const std::string velocity_target = lookup("action_velocity_target");
            control_dt_ = std::stod(lookup("control_dt"));
            if (input_layout != "current_plus_term_major_history") {
                throw std::runtime_error("The supplied ONNX is not a TCN policy");
            }

            const std::string expected_velocity_target = real_obs_ ? "zero" : "qdot_ref_current";
            if (velocity_target != expected_velocity_target) {
                throw std::runtime_error("The supplied H2 policy has the wrong action contract");
            }

            if (real_obs_) {
                if (lookup("joint_velocity_encoding") != "first_order_low_pass" ||
                    lookup("joint_velocity_filter_type") != "first_order_low_pass_exact") {
                    throw std::runtime_error("Unsupported H2 Real-Obs joint velocity filter");
                }

                joint_velocity_filter_cutoff_hz_ = std::stof(lookup("joint_velocity_filter_cutoff_hz"));
                const float sample_rate = std::stof(lookup("joint_velocity_filter_sample_rate_hz"));
                if (joint_velocity_filter_cutoff_hz_ <= 0.0f || std::abs(sample_rate - 50.0f) > 0.01f) {
                    throw std::runtime_error("Invalid H2 Real-Obs joint velocity filter metadata");
                }

            }

            if (joint_names_.size() != kJoints || default_q_.size() != kJoints || action_scale_.size() != kJoints ||
                kp_.size() != kJoints || kd_.size() != kJoints) {
                throw std::runtime_error("ONNX joint metadata must contain 29 values");
            }

            for (int joint = 0; joint < kJoints; ++joint) {
                const float exact_scale = ExactH2ActionScale(joint_names_[joint]);
                if (std::abs(action_scale_[joint] - exact_scale) > 5.1e-4f) {
                    throw std::runtime_error("Unexpected H2 action scale in ONNX metadata");
                }

                action_scale_[joint] = exact_scale;
            }

        }

        std::array<float, kJoints> Run(std::vector<float>& observation) {
            if (static_cast<int>(observation.size()) != observation_dim_) {
                throw std::runtime_error("Internal GMT observation size mismatch");
            }

            const std::array<int64_t, 2> shape{1, observation_dim_};
            auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            auto tensor = Ort::Value::CreateTensor<float>(memory, observation.data(), observation.size(), shape.data(), shape.size());
            const char* inputs[]  = {input_name_.c_str()};
            const char* outputs[] = {output_name_.c_str()};
            auto result           = session_.Run(Ort::RunOptions{nullptr}, inputs, &tensor, 1, outputs, 1);
            const float* data     = result[0].GetTensorData<float>();
            std::array<float, kJoints> action{};
            for (int joint = 0; joint < kJoints; ++joint) {
                if (!std::isfinite(data[joint])) {
                    throw std::runtime_error("ONNX inference returned NaN/Inf action");
                }

                action[joint] = std::clamp(data[joint], -action_clip_, action_clip_);
            }

            return action;
        }

        const std::vector<std::string>& JointNames() const { return joint_names_; }
        const std::vector<float>& DefaultQ() const { return default_q_; }
        const std::vector<float>& ActionScale() const { return action_scale_; }
        const std::vector<float>& Kp() const { return kp_; }
        const std::vector<float>& Kd() const { return kd_; }
        int ObservationDim() const { return observation_dim_; }
        double ControlDt() const { return control_dt_; }
        bool IsRealObs() const { return real_obs_; }
        float JointVelocityFilterCutoffHz() const { return joint_velocity_filter_cutoff_hz_; }

       private:
        Ort::Env env_;
        Ort::SessionOptions options_;
        Ort::Session session_;
        std::string input_name_;
        std::string output_name_;
        std::vector<std::string> joint_names_;
        std::vector<float> default_q_;
        std::vector<float> action_scale_;
        float action_clip_ = std::numeric_limits<float>::max();
        std::vector<float> kp_;
        std::vector<float> kd_;
        int observation_dim_ = 0;
        double control_dt_ = 0.02;
        bool real_obs_ = false;
        float joint_velocity_filter_cutoff_hz_ = 0.0f;
    };

    class Simulation {
       public:
        explicit Simulation(const Args& args) : args_(args), policy_(args.policy), motion_(LoadMotion(args.motion)) {
            char error[1024]{};
            model_.reset(mj_loadXML(args.model.c_str(), nullptr, error, sizeof(error)));
            if (!model_) {
                throw std::runtime_error(std::string("MuJoCo load failed: ") + error);
            }

            data_.reset(mj_makeData(model_.get()));
            reference_data_.reset(mj_makeData(model_.get()));
            model_->opt.timestep = args.sim_dt;
            root_joint_          = Id(mjOBJ_JOINT, "floating_base_joint");
            root_qpos_           = model_->jnt_qposadr[root_joint_];
            root_qvel_           = model_->jnt_dofadr[root_joint_];
            pelvis_              = Id(mjOBJ_BODY, "pelvis");
            for (int i = 0; i < kJoints; ++i) {
                const int joint = Id(mjOBJ_JOINT, policy_.JointNames()[i].c_str());
                qpos_[i]        = model_->jnt_qposadr[joint];
                qvel_[i]        = model_->jnt_dofadr[joint];
                model_->dof_armature[qvel_[i]] = 0.01;
                actuator_[i]    = -1;
                for (int actuator = 0; actuator < model_->nu; ++actuator) {
                    if (model_->actuator_trnid[2 * actuator] == joint) {
                        actuator_[i] = actuator;
                        break;
                    }
                }

                if (actuator_[i] < 0) {
                    throw std::runtime_error("No actuator for " + policy_.JointNames()[i]);
                }
            }

            if (args_.explicit_pd) {
                const std::array<const char*, 2> head_joints{
                    "head_pitch_joint", "head_yaw_joint"};
                for (int index = 0; index < 2; ++index) {
                    const int joint = Id(mjOBJ_JOINT, head_joints[index]);
                    head_qpos_[index] = model_->jnt_qposadr[joint];
                    head_qvel_[index] = model_->jnt_dofadr[joint];
                    head_actuator_[index] = -1;
                    for (int actuator = 0; actuator < model_->nu; ++actuator) {
                        if (model_->actuator_trnid[2 * actuator] == joint) {
                            head_actuator_[index] = actuator;
                            break;
                        }

                    }

                    if (head_actuator_[index] < 0) {
                        throw std::runtime_error(
                            std::string("No actuator for ") + head_joints[index]);
                    }

                }

            }

            physics_steps_ = static_cast<int>(std::lround(policy_.ControlDt() / args.sim_dt));
            if (std::abs(physics_steps_ * args.sim_dt - policy_.ControlDt()) > 1.0e-9) {
                throw std::runtime_error("control_dt must be an integer multiple of sim_dt");
            }

            if (policy_.IsRealObs()) {
                if (args.contact_config.empty() || args.inekf_config.empty() || args.aux_calibration.empty()) {
                    throw std::runtime_error("H2 Real-Obs C++ requires --contact-config, --inekf-config and --aux-calibration");
                }

                contact_config_ = contact_estimation::loadContactEstimatorConfig(args.contact_config);
                contact_config_.estimator.sim_contact_override = false;
                inekf_config_ = state_estimation::inekf::loadInEkfEstimatorConfig(args.inekf_config);
                if (contact_config_.robot.joint_order.size() != kJoints) {
                    throw std::runtime_error("H2 InEKF contact config must contain 29 joints");
                }

                for (int index = 0; index < kJoints; ++index) {
                    const auto& name = contact_config_.robot.joint_order[index];
                    const auto it = std::find(policy_.JointNames().begin(), policy_.JointNames().end(), name);
                    if (it == policy_.JointNames().end()) {
                        throw std::runtime_error("InEKF joint missing from ONNX metadata: " + name);
                    }

                    estimator_joint_index_[index] = static_cast<int>(it - policy_.JointNames().begin());
                }

                int gyro_sensor = mj_name2id(model_.get(), mjOBJ_SENSOR, "imu_ang_vel");
                if (gyro_sensor < 0) {
                    gyro_sensor = Id(mjOBJ_SENSOR, "imu_gyro");
                }

                int accel_sensor = mj_name2id(model_.get(), mjOBJ_SENSOR, "imu_lin_acc");
                if (accel_sensor < 0) {
                    accel_sensor = Id(mjOBJ_SENSOR, "imu_acc");
                }

                imu_gyro_ = model_->sensor_adr[gyro_sensor];
                imu_quat_ = model_->sensor_adr[Id(mjOBJ_SENSOR, "imu_quat")];
                imu_accel_ = model_->sensor_adr[accel_sensor];
                aux_noise_ = std::make_unique<AuxNoise>(args.aux_calibration, policy_.ControlDt());
                std::cout << "[sim2sim-cpp] H2 Real-Obs: H2 InEKF 200 Hz, torque contact, auxiliary calibration "
                          << args.aux_calibration << '\n';
            }

            if (!args.obs_csv.empty()) {
                obs_csv_.open(args.obs_csv);
                if (!obs_csv_) {
                    throw std::runtime_error("Cannot open observation CSV: " + args.obs_csv);
                }

                obs_csv_ << "step,sim_time_s,reference_step";
                for (int index = 0; index < policy_.ObservationDim(); ++index) {
                    obs_csv_ << ",obs_" << index;
                }

                obs_csv_ << '\n' << std::setprecision(9);
            }

            Reset();
        }

        mjModel* Model() { return model_.get(); }
        mjData* Data() { return data_.get(); }
        int Pelvis() const { return pelvis_; }
        int StepIndex() const { return total_step_; }
        double ControlDt() const { return policy_.ControlDt(); }
        double PelvisZ() const { return data_->qpos[root_qpos_ + 2]; }
        double MinPelvisZ() const { return min_pelvis_z_; }
        int AuxValidSteps() const { return aux_valid_steps_; }
        std::uint64_t InEkfCorrections() const {
            return estimator_ ? estimator_->state().correction_count : 0;
        }
        double InEkfVelocityRmse() const {
            return aux_valid_steps_ > 0 ? std::sqrt(inekf_velocity_squared_error_ / aux_valid_steps_) : 0.0;
        }
        double JointPositionL1() const {
            double result = 0.0;
            for (int joint = 0; joint < kJoints; ++joint) {
                result += std::abs(data_->qpos[qpos_[joint]]);
            }

            return result;
        }

        double JointVelocityL1() const {
            double result = 0.0;
            for (int joint = 0; joint < kJoints; ++joint) {
                result += std::abs(data_->qvel[qvel_[joint]]);
            }

            return result;
        }

        double ActionL1() const {
            double result = 0.0;
            for (float action : last_action_) {
                result += std::abs(action);
            }

            return result;
        }

        int MaxSteps() const {
            if (args_.max_steps > 0) {
                return args_.max_steps;
            }

            return args_.loop ? std::numeric_limits<int>::max() : motion_.length;
        }

        void AddReferenceGeoms(mjvScene& scene, mjvScene& reference_scene, const mjvOption& option,
                               mjvCamera& camera) const {
            const std::array<float, 4> rgba{0.65f, 0.25f, 1.0f, 0.28f};
            if (args_.ref_viz == "mesh" || args_.ref_viz == "both") {
                mjv_updateScene(model_.get(), reference_data_.get(), &option, nullptr, &camera, mjCAT_ALL,
                                &reference_scene);
                for (int source_index = 0;
                     source_index < reference_scene.ngeom && scene.ngeom < scene.maxgeom; ++source_index) {
                    const mjvGeom& source = reference_scene.geoms[source_index];
                    if (source.objtype != mjOBJ_GEOM || source.objid < 0 || model_->geom_bodyid[source.objid] == 0) {
                        continue;
                    }

                    mjvGeom& geom = scene.geoms[scene.ngeom++];
                    geom          = source;
                    for (int axis = 0; axis < 3; ++axis) {
                        geom.pos[axis] += args_.ref_offset[axis];
                    }

                    std::copy(rgba.begin(), rgba.end(), geom.rgba);
                    geom.matid    = -1;
                    geom.texcoord = 0;
                    geom.category = mjCAT_DECOR;
                    geom.objtype  = mjOBJ_UNKNOWN;
                    geom.objid    = -1;
                    geom.segid    = -1;
                }
            }

            if (args_.ref_viz == "skeleton" || args_.ref_viz == "both") {
                static const std::array<std::array<const char*, 2>, 13> edges{{
                    {{"pelvis", "left_hip_roll_link"}},
                    {{"left_hip_roll_link", "left_knee_link"}},
                    {{"left_knee_link", "left_ankle_roll_link"}},
                    {{"pelvis", "right_hip_roll_link"}},
                    {{"right_hip_roll_link", "right_knee_link"}},
                    {{"right_knee_link", "right_ankle_roll_link"}},
                    {{"pelvis", "torso_link"}},
                    {{"torso_link", "left_shoulder_roll_link"}},
                    {{"left_shoulder_roll_link", "left_elbow_link"}},
                    {{"left_elbow_link", "left_wrist_yaw_link"}},
                    {{"torso_link", "right_shoulder_roll_link"}},
                    {{"right_shoulder_roll_link", "right_elbow_link"}},
                    {{"right_elbow_link", "right_wrist_yaw_link"}},
                }};
                auto position = [&](const char* name) {
                    const int body = mj_name2id(model_.get(), mjOBJ_BODY, name);
                    return std::array<mjtNum, 3>{reference_data_->xpos[3 * body] + args_.skeleton_offset[0],
                                                 reference_data_->xpos[3 * body + 1] + args_.skeleton_offset[1],
                                                 reference_data_->xpos[3 * body + 2] + args_.skeleton_offset[2]};
                };
                const std::array<mjtNum, 3> zero{0.0, 0.0, 0.0};
                const std::array<mjtNum, 9> identity{1, 0, 0, 0, 1, 0, 0, 0, 1};
                for (const auto& edge : edges) {
                    if (scene.ngeom >= scene.maxgeom) {
                        break;
                    }

                    auto begin    = position(edge[0]);
                    auto end      = position(edge[1]);
                    mjvGeom& geom = scene.geoms[scene.ngeom++];
                    mjv_initGeom(&geom, mjGEOM_CAPSULE, zero.data(), zero.data(), identity.data(), rgba.data());
                    mjv_connector(&geom, mjGEOM_CAPSULE, 0.02, begin.data(), end.data());
                    geom.category = mjCAT_DECOR;
                }

                const auto torso             = position("torso_link");
                auto head                    = torso;
                const int torso_id           = mj_name2id(model_.get(), mjOBJ_BODY, "torso_link");
                const mjtNum* torso_rotation = reference_data_->xmat + 9 * torso_id;
                const std::array<mjtNum, 3> head_local{0.01, 0.0, 0.55};
                for (int row = 0; row < 3; ++row) {
                    for (int column = 0; column < 3; ++column) {
                        head[row] += torso_rotation[3 * row + column] * head_local[column];
                    }
                }

                if (scene.ngeom + 2 <= scene.maxgeom) {
                    mjvGeom& neck = scene.geoms[scene.ngeom++];
                    mjv_initGeom(&neck, mjGEOM_CAPSULE, zero.data(), zero.data(), identity.data(), rgba.data());
                    mjv_connector(&neck, mjGEOM_CAPSULE, 0.02, torso.data(), head.data());
                    mjvGeom& sphere = scene.geoms[scene.ngeom++];
                    const std::array<mjtNum, 3> size{0.09, 0.0, 0.0};
                    mjv_initGeom(&sphere, mjGEOM_SPHERE, size.data(), head.data(), identity.data(), rgba.data());
                }

                static const std::array<const char*, 14> nodes{"pelvis",
                                                               "left_hip_roll_link",
                                                               "left_knee_link",
                                                               "left_ankle_roll_link",
                                                               "right_hip_roll_link",
                                                               "right_knee_link",
                                                               "right_ankle_roll_link",
                                                               "torso_link",
                                                               "left_shoulder_roll_link",
                                                               "left_elbow_link",
                                                               "left_wrist_yaw_link",
                                                               "right_shoulder_roll_link",
                                                               "right_elbow_link",
                                                               "right_wrist_yaw_link"};
                const std::array<mjtNum, 3> joint_size{0.03, 0.0, 0.0};
                for (const char* node : nodes) {
                    if (scene.ngeom >= scene.maxgeom) {
                        break;
                    }

                    const auto point = position(node);
                    mjvGeom& sphere  = scene.geoms[scene.ngeom++];
                    mjv_initGeom(&sphere, mjGEOM_SPHERE, joint_size.data(), point.data(), identity.data(), rgba.data());
                    sphere.category = mjCAT_DECOR;
                }
            }
        }

        void Step() {
            if (args_.loop && step_ >= static_cast<int>(motion_.length)) {
                Reset();
            }

            const auto& reference = Frame(0);
            if (step_ > 0) {
                for (int joint = 0; joint < kJoints; ++joint) {
                    q_command_[joint] += std::clamp(reference[joint] - q_command_[joint], -0.12f, 0.12f);
                }
            }

            std::vector<float> observation(policy_.ObservationDim());
            BuildObservation(observation);
            if (obs_csv_) {
                const double expected_time = step_ * policy_.ControlDt();
                if (std::abs(data_->time - expected_time) > 1.0e-6) {
                    throw std::runtime_error("H2 sim2sim sensor/reference timestamps diverged");
                }

                const int reference_step = args_.loop ? step_ % static_cast<int>(motion_.length)
                                                     : std::min(step_, static_cast<int>(motion_.length) - 1);
                obs_csv_ << step_ << ',' << data_->time << ',' << reference_step;
                for (float value : observation) {
                    obs_csv_ << ',' << value;
                }

                obs_csv_ << '\n';
            }

            const auto action = policy_.Run(observation);
            std::array<double, kJoints> q_des{};
            for (int joint = 0; joint < kJoints; ++joint) {
                q_des[joint]        = q_command_[joint] + policy_.ActionScale()[joint] * action[joint];
                last_action_[joint] = action[joint];
            }

            for (int substep = 0; substep < physics_steps_; ++substep) {
                std::fill(data_->ctrl, data_->ctrl + model_->nu, 0.0);
                for (int joint = 0; joint < kJoints; ++joint) {
                    double control = q_des[joint];
                    if (args_.explicit_pd) {
                        control = policy_.Kp()[joint] * (q_des[joint] - data_->qpos[qpos_[joint]]) -
                                  policy_.Kd()[joint] * data_->qvel[qvel_[joint]];
                        const int actuator = actuator_[joint];
                        if (model_->actuator_ctrllimited[actuator]) {
                            control = std::clamp(
                                control,
                                model_->actuator_ctrlrange[2 * actuator],
                                model_->actuator_ctrlrange[2 * actuator + 1]);
                        }

                    }

                    data_->ctrl[actuator_[joint]] = control;
                }

                if (args_.explicit_pd) {
                    for (int index = 0; index < 2; ++index) {
                        const int actuator = head_actuator_[index];
                        double control = -50.0 * data_->qpos[head_qpos_[index]] -
                                         5.0 * data_->qvel[head_qvel_[index]];
                        if (model_->actuator_ctrllimited[actuator]) {
                            control = std::clamp(
                                control,
                                model_->actuator_ctrlrange[2 * actuator],
                                model_->actuator_ctrlrange[2 * actuator + 1]);
                        }

                        data_->ctrl[actuator] = control;
                    }

                }

                mj_step(model_.get(), data_.get());
                if (policy_.IsRealObs()) {
                    mj_forward(model_.get(), data_.get());
                    estimator_->update(SensorSample());
                }

                min_pelvis_z_ = std::min(min_pelvis_z_, data_->qpos[root_qpos_ + 2]);
            }

            SetReference(reference);

            ++step_;
            ++total_step_;
        }

       private:
        struct ModelDeleter {
            void operator()(mjModel* value) const { mj_deleteModel(value); }
        };
        struct DataDeleter {
            void operator()(mjData* value) const { mj_deleteData(value); }
        };

        int Id(mjtObj type, const char* name) const {
            const int id = mj_name2id(model_.get(), type, name);
            if (id < 0) {
                throw std::runtime_error(std::string("Missing MuJoCo object: ") + name);
            }

            return id;
        }

        const std::array<float, kFrameDim>& Frame(int offset) const {
            int index = step_ + offset;
            if (args_.loop) {
                index %= static_cast<int>(motion_.length);
                if (index < 0) {
                    index += motion_.length;
                }
            } else {
                index = std::clamp(index, 0, static_cast<int>(motion_.length) - 1);
            }

            return motion_.frames[index];
        }

        inekf_estimator::H2SensorSample SensorSample() {
            inekf_estimator::H2SensorSample sample;
            sample.sequence = ++estimator_sequence_;
            sample.timestamp_s = estimator_time_offset_ + data_->time;
            for (int index = 0; index < kJoints; ++index) {
                const int joint = estimator_joint_index_[index];
                sample.joint_position(index) = data_->qpos[qpos_[joint]];
                sample.joint_velocity(index) = data_->qvel[qvel_[joint]];
                sample.joint_torque(index) = data_->actuator_force[actuator_[joint]];
            }

            for (int axis = 0; axis < 4; ++axis) {
                sample.imu_quaternion_wxyz(axis) = data_->sensordata[imu_quat_ + axis];
            }

            for (int axis = 0; axis < 3; ++axis) {
                sample.imu_gyro_B(axis) = data_->sensordata[imu_gyro_ + axis];
                sample.imu_accel_B(axis) = data_->sensordata[imu_accel_ + axis];
            }

            return sample;
        }

        void InitializeEstimator() {
            estimator_ = std::make_unique<inekf_estimator::H2InEkfEstimator>(contact_config_, inekf_config_);
            estimator_->requestInitialization();
            const auto first = SensorSample();
            Eigen::Quaterniond orientation(first.imu_quaternion_wxyz(0), first.imu_quaternion_wxyz(1),
                                           first.imu_quaternion_wxyz(2), first.imu_quaternion_wxyz(3));
            orientation.normalize();
            const Eigen::Vector3d gravity_body =
                orientation.conjugate() * Eigen::Vector3d(0.0, 0.0, -1.0);
            const int preroll_samples = std::max(
                static_cast<int>(inekf_config_.initialization.min_samples),
                static_cast<int>(std::ceil(inekf_config_.initialization.duration_s / args_.sim_dt)) + 1);
            for (int index = 0; index < preroll_samples; ++index) {
                auto sample = first;
                sample.sequence = index + 1;
                sample.timestamp_s = index * args_.sim_dt;
                sample.joint_velocity.setZero();
                sample.joint_torque.setZero();
                sample.imu_gyro_B.setZero();
                sample.imu_accel_B = -9.81 * gravity_body;
                estimator_->update(sample);
            }

            if (!estimator_->initialized()) {
                throw std::runtime_error("H2 InEKF static initialization failed: " + estimator_->lastError());
            }

            estimator_sequence_ = preroll_samples;
            estimator_time_offset_ = preroll_samples * args_.sim_dt;
            aux_noise_->Reset(static_cast<int>(motion_.length));
            std::cout << "[sim2sim-cpp] InEKF initialized with " << preroll_samples
                      << " synthetic static IMU samples; live samples use MuJoCo IMU and joint states\n";
        }

        void Reset() {
            mj_resetData(model_.get(), data_.get());
            const auto& frame = motion_.frames[0];
            std::copy(frame.begin() + 29, frame.begin() + 32, data_->qpos + root_qpos_);
            std::copy(frame.begin() + 32, frame.begin() + 36, data_->qpos + root_qpos_ + 3);
            mjtNum rotation[9]{};
            mju_quat2Mat(rotation, data_->qpos + root_qpos_ + 3);
            const std::array<mjtNum, 3> linear_body{frame[74], frame[75], 0.0};
            const std::array<mjtNum, 3> angular_world{0.0, 0.0, frame[76]};
            for (int row = 0; row < 3; ++row) {
                for (int column = 0; column < 3; ++column) {
                    data_->qvel[root_qvel_ + row] += rotation[3 * row + column] * linear_body[column];
                    data_->qvel[root_qvel_ + 3 + row] += rotation[3 * column + row] * angular_world[column];
                }

            }

            for (int joint = 0; joint < kJoints; ++joint) {
                data_->qpos[qpos_[joint]] = frame[joint];
                q_command_[joint]         = frame[joint];
            }

            std::fill(last_action_.begin(), last_action_.end(), 0.0f);
            initialized_history_               = false;
            filtered_joint_velocity_initialized_ = false;
            yaw_anchors_initialized_           = false;
            step_                              = 0;
            mj_forward(model_.get(), data_.get());
            if (policy_.IsRealObs()) {
                InitializeEstimator();
            }

            min_pelvis_z_ = std::min(min_pelvis_z_, data_->qpos[root_qpos_ + 2]);
            SetReference(frame);
        }

        void SetReference(const std::array<float, kFrameDim>& frame) {
            mj_resetData(model_.get(), reference_data_.get());
            std::copy(frame.begin() + 29, frame.begin() + 32, reference_data_->qpos + root_qpos_);
            std::copy(frame.begin() + 32, frame.begin() + 36, reference_data_->qpos + root_qpos_ + 3);
            for (int joint = 0; joint < kJoints; ++joint) {
                reference_data_->qpos[qpos_[joint]] = frame[joint];
            }

            mj_forward(model_.get(), reference_data_.get());
        }

        void Push(std::vector<float>& output, int& cursor, const float* values, int count) const {
            std::copy(values, values + count, output.begin() + cursor);
            cursor += count;
        }

        void BuildObservation(std::vector<float>& output) {
            const auto& reference = Frame(0);
            mjtNum velocity[6]{};
            mj_objectVelocity(model_.get(), data_.get(), mjOBJ_XBODY, pelvis_, velocity, 1);
            mjtNum imu_rotation[9]{};
            if (policy_.IsRealObs()) {
                mju_quat2Mat(imu_rotation, data_->sensordata + imu_quat_);
            }

            const mjtNum* rotation = policy_.IsRealObs() ? imu_rotation : data_->xmat + 9 * pelvis_;
            const mjtNum* angular_source = policy_.IsRealObs() ? data_->sensordata + imu_gyro_ : velocity;
            const std::array<float, 3> angular{static_cast<float>(angular_source[0]),
                                               static_cast<float>(angular_source[1]),
                                               static_cast<float>(angular_source[2])};
            const std::array<float, 3> linear{static_cast<float>(velocity[3]), static_cast<float>(velocity[4]),
                                              static_cast<float>(velocity[5])};
            const std::array<float, 3> gravity{static_cast<float>(-rotation[6]), static_cast<float>(-rotation[7]),
                                               static_cast<float>(-rotation[8])};

            std::array<float, 125> command{};
            int command_cursor = 0;
            for (int horizon : {0, 5, 10, 20}) {
                const auto& frame = Frame(horizon);
                const float* q    = horizon == 0 ? q_command_.data() : frame.data();
                for (int joint = 0; joint < kJoints; ++joint) {
                    command[command_cursor++] = q[joint] - policy_.DefaultQ()[joint];
                }
            }

            command[116] = reference[74];
            command[117] = reference[75];
            if (policy_.IsRealObs()) {
                command[118] = reference[39];
                command[119] = reference[40];
                command[120] = reference[41];
                command[121] = reference[81];
                command[122] = reference[42];
                command[123] = reference[43];
                command[124] = reference[80];
            } else {
                command[118] = reference[76];
                command[119] = reference[77];
            }

            std::array<float, kJoints> q_offset{};
            std::array<float, kJoints> q_velocity{};
            for (int joint = 0; joint < kJoints; ++joint) {
                q_offset[joint]   = data_->qpos[qpos_[joint]] - policy_.DefaultQ()[joint];
                q_velocity[joint] = data_->qvel[qvel_[joint]];
            }

            if (policy_.IsRealObs()) {
                if (!filtered_joint_velocity_initialized_) {
                    filtered_joint_velocity_ = q_velocity;
                    filtered_joint_velocity_initialized_ = true;
                } else {
                    const float alpha = 1.0f - std::exp(
                        -2.0f * static_cast<float>(M_PI) * policy_.JointVelocityFilterCutoffHz() *
                        static_cast<float>(policy_.ControlDt()));
                    for (int joint = 0; joint < kJoints; ++joint) {
                        filtered_joint_velocity_[joint] +=
                            alpha * (q_velocity[joint] - filtered_joint_velocity_[joint]);
                    }

                }

                q_velocity = filtered_joint_velocity_;
            }

            const float heading       = std::atan2(rotation[3], rotation[0]);
            const float dx            = static_cast<float>(data_->qpos[root_qpos_] - reference[29]);
            const float dy            = static_cast<float>(data_->qpos[root_qpos_ + 1] - reference[30]);
            const float cosine        = std::cos(reference[78]);
            const float sine          = std::sin(reference[78]);
            const float heading_error = heading - reference[78];
            const std::array<float, 8> tracking{cosine * dx + sine * dy,
                                                -sine * dx + cosine * dy,
                                                std::sin(heading_error),
                                                std::cos(heading_error),
                                                static_cast<float>(data_->qpos[root_qpos_ + 2]) - reference[79],
                                                static_cast<float>(data_->qpos[root_qpos_ + 2]) - motion_.frames[0][79] - reference[80],
                                                gravity[0] - reference[42],
                                                gravity[1] - reference[43]};
            const std::array<float, 10> targets{reference[39], reference[40], reference[41], reference[79], reference[80],
                                                reference[81], reference[42], reference[43], reference[82], reference[83]};

            std::array<float, 6> inekf_aux{};
            if (policy_.IsRealObs()) {
                const auto& state = estimator_->state();
                const float estimated_heading = std::atan2(state.R_W_B(1, 0), state.R_W_B(0, 0));
                if (!yaw_anchors_initialized_) {
                    actual_yaw_anchor_    = estimated_heading;
                    reference_yaw_anchor_ = reference[78];
                    yaw_anchors_initialized_ = true;
                }

                const float yaw_error =
                    (estimated_heading - actual_yaw_anchor_) - (reference[78] - reference_yaw_anchor_);
                inekf_aux = aux_noise_->Apply(step_, state.v_B, yaw_error, state.healthy && state.initialized);
                if (inekf_aux[5] > 0.5f) {
                    ++aux_valid_steps_;
                    for (int axis = 0; axis < 3; ++axis) {
                        const double error = state.v_B(axis) - linear[axis];
                        inekf_velocity_squared_error_ += error * error;
                    }
                }
            }

            int cursor = 0;
            Push(output, cursor, angular.data(), 3);
            Push(output, cursor, gravity.data(), 3);
            if (policy_.IsRealObs()) {
                Push(output, cursor, q_offset.data(), kJoints);
                Push(output, cursor, q_velocity.data(), kJoints);
                Push(output, cursor, last_action_.data(), kJoints);
                Push(output, cursor, command.data(), 125);
                Push(output, cursor, inekf_aux.data(), 6);
            } else {
                Push(output, cursor, command.data(), 120);
                Push(output, cursor, q_offset.data(), kJoints);
                Push(output, cursor, q_velocity.data(), kJoints);
                Push(output, cursor, last_action_.data(), kJoints);
                Push(output, cursor, linear.data(), 3);
                Push(output, cursor, tracking.data(), 8);
                Push(output, cursor, targets.data(), 10);
            }

            const std::array<const float*, 6> history_values{linear.data(),   angular.data(),    gravity.data(),
                                                             q_offset.data(), q_velocity.data(), last_action_.data()};
            const std::array<int, 6> history_dims{3, 3, 3, 29, 29, 29};
            const int first_history_term = policy_.IsRealObs() ? 1 : 0;
            for (int term = first_history_term; term < 6; ++term) {
                auto& buffer  = history_[term];
                const int dim = history_dims[term];
                if (!initialized_history_) {
                    for (int frame = 0; frame < kHistory; ++frame) {
                        std::copy(history_values[term], history_values[term] + dim, buffer.begin() + frame * dim);
                    }

                } else {
                    std::move(buffer.begin() + dim, buffer.end(), buffer.begin());
                    std::copy(history_values[term], history_values[term] + dim, buffer.end() - dim);
                }

                Push(output, cursor, buffer.data(), kHistory * dim);
            }

            initialized_history_ = true;
            if (cursor != policy_.ObservationDim()) {
                throw std::runtime_error("Internal GMT observation size mismatch");
            }
        }

        Args args_;
        Policy policy_;
        Motion motion_;
        std::unique_ptr<mjModel, ModelDeleter> model_;
        std::unique_ptr<mjData, DataDeleter> data_;
        std::unique_ptr<mjData, DataDeleter> reference_data_;
        std::array<int, kJoints> qpos_{};
        std::array<int, kJoints> qvel_{};
        std::array<int, kJoints> actuator_{};
        std::array<int, 2> head_qpos_{};
        std::array<int, 2> head_qvel_{};
        std::array<int, 2> head_actuator_{};
        std::array<int, kJoints> estimator_joint_index_{};
        contact_estimation::ContactEstimatorConfig contact_config_;
        state_estimation::inekf::InEkfEstimatorConfig inekf_config_;
        std::unique_ptr<inekf_estimator::H2InEkfEstimator> estimator_;
        std::unique_ptr<AuxNoise> aux_noise_;
        std::uint64_t estimator_sequence_ = 0;
        double estimator_time_offset_ = 0.0;
        int imu_gyro_ = -1;
        int imu_quat_ = -1;
        int imu_accel_ = -1;
        std::ofstream obs_csv_;
        int aux_valid_steps_ = 0;
        double inekf_velocity_squared_error_ = 0.0;
        std::array<float, kJoints> q_command_{};
        std::array<float, kJoints> last_action_{};
        std::array<float, kJoints> filtered_joint_velocity_{};
        std::array<std::vector<float>, 6> history_{std::vector<float>(30),  std::vector<float>(30),  std::vector<float>(30),
                                                   std::vector<float>(290), std::vector<float>(290), std::vector<float>(290)};
        int root_joint_           = -1;
        int root_qpos_            = -1;
        int root_qvel_            = -1;
        int pelvis_               = -1;
        int physics_steps_        = 4;
        int step_                 = 0;
        int total_step_           = 0;
        double min_pelvis_z_      = std::numeric_limits<double>::infinity();
        bool initialized_history_ = false;
        bool filtered_joint_velocity_initialized_ = false;
        bool yaw_anchors_initialized_ = false;
        float actual_yaw_anchor_ = 0.0f;
        float reference_yaw_anchor_ = 0.0f;
    };

    struct CameraInput {
        const mjModel* model = nullptr;
        mjvScene* scene      = nullptr;
        mjvCamera* camera    = nullptr;
        double last_x        = 0.0;
        double last_y        = 0.0;
    };

    void CursorPositionCallback(GLFWwindow* window, double cursor_x, double cursor_y) {
        auto* input = static_cast<CameraInput*>(glfwGetWindowUserPointer(window));
        if (!input) {
            return;
        }

        const double delta_x = cursor_x - input->last_x;
        const double delta_y = cursor_y - input->last_y;
        input->last_x        = cursor_x;
        input->last_y        = cursor_y;
        const bool left      = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
        const bool right     = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
        const bool middle    = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS;
        if (!left && !right && !middle) {
            return;
        }

        int width  = 0;
        int height = 0;
        glfwGetWindowSize(window, &width, &height);
        if (height <= 0) {
            return;
        }

        const bool shift = glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                           glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS;
        int action = mjMOUSE_ROTATE_V;
        if (middle) {
            action = mjMOUSE_ZOOM;
        } else if (right) {
            action = shift ? mjMOUSE_MOVE_H : mjMOUSE_MOVE_V;
        } else {
            action = shift ? mjMOUSE_ROTATE_H : mjMOUSE_ROTATE_V;
        }

        mjv_moveCamera(input->model, action, delta_x / height, delta_y / height, input->scene, input->camera);
    }

    void ScrollCallback(GLFWwindow* window, double x_offset, double y_offset) {
        static_cast<void>(x_offset);
        auto* input = static_cast<CameraInput*>(glfwGetWindowUserPointer(window));
        if (!input) {
            return;
        }

        mjv_moveCamera(input->model, mjMOUSE_ZOOM, 0.0, -0.05 * y_offset, input->scene, input->camera);
    }

    void RunViewer(Simulation& simulation, bool realtime) {
        if (!glfwInit()) {
            throw std::runtime_error("GLFW initialization failed");
        }

        GLFWwindow* window = glfwCreateWindow(1280, 900, "H2 TCN sim2sim C++", nullptr, nullptr);
        if (!window) {
            glfwTerminate();
            throw std::runtime_error("GLFW window creation failed");
        }

        glfwMakeContextCurrent(window);
        glfwSwapInterval(1);
        mjvCamera camera;
        mjvOption option;
        mjvScene scene;
        mjvScene reference_scene;
        mjrContext context;
        mjv_defaultCamera(&camera);
        mjv_defaultOption(&option);
        mjv_defaultScene(&scene);
        mjv_defaultScene(&reference_scene);
        mjr_defaultContext(&context);
        mjv_makeScene(simulation.Model(), &scene, 2000);
        mjv_makeScene(simulation.Model(), &reference_scene, 2000);
        mjr_makeContext(simulation.Model(), &context, mjFONTSCALE_150);
        camera.type        = mjCAMERA_TRACKING;
        camera.trackbodyid = simulation.Pelvis();
        camera.distance    = 3.0;
        CameraInput camera_input{simulation.Model(), &scene, &camera};
        glfwGetCursorPos(window, &camera_input.last_x, &camera_input.last_y);
        glfwSetWindowUserPointer(window, &camera_input);
        glfwSetCursorPosCallback(window, CursorPositionCallback);
        glfwSetScrollCallback(window, ScrollCallback);
        bool playing       = true;
        bool mouse_was_down = false;
        bool space_was_down = false;
        while (!glfwWindowShouldClose(window) && !stop_requested) {
            const auto begin = std::chrono::steady_clock::now();
            if (playing) {
                if (simulation.StepIndex() < simulation.MaxSteps()) {
                    simulation.Step();
                } else {
                    playing = false;
                }
            }

            int width  = 0;
            int height = 0;
            glfwGetFramebufferSize(window, &width, &height);
            const mjrRect viewport{0, 0, width, height};
            mjv_updateScene(simulation.Model(), simulation.Data(), &option, nullptr, &camera, mjCAT_ALL, &scene);
            simulation.AddReferenceGeoms(scene, reference_scene, option, camera);
            mjr_render(viewport, &scene, &context);
            const mjrRect button{20, height - 70, 170, 50};
            mjr_label(button, mjFONT_BIG, playing ? "PAUSE" : "START", playing ? 0.10f : 0.18f,
                      playing ? 0.32f : 0.18f, playing ? 0.16f : 0.52f, 0.92f, 1.0f, 1.0f, 1.0f, &context);
            mjr_text(mjFONT_BIG, playing ? "PAUSE" : "START", &context, 0.025f, 0.92f, 1.0f, 1.0f, 1.0f);
            glfwSwapBuffers(window);
            glfwPollEvents();

            const bool mouse_down = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
            if (mouse_down && !mouse_was_down) {
                double cursor_x = 0.0;
                double cursor_y = 0.0;
                int window_width = 0;
                int window_height = 0;
                glfwGetCursorPos(window, &cursor_x, &cursor_y);
                glfwGetWindowSize(window, &window_width, &window_height);
                const double pixel_x = cursor_x * width / window_width;
                const double pixel_y = height - cursor_y * height / window_height;
                if (pixel_x >= button.left && pixel_x <= button.left + button.width && pixel_y >= button.bottom &&
                    pixel_y <= button.bottom + button.height) {
                    playing = !playing;
                }
            }

            mouse_was_down       = mouse_down;
            const bool space_down = glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS;
            if (space_down && !space_was_down) {
                playing = !playing;
            }

            space_was_down = space_down;
            if (realtime && playing) {
                std::this_thread::sleep_until(begin + std::chrono::duration<double>(simulation.ControlDt()));
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }

        mjr_freeContext(&context);
        mjv_freeScene(&reference_scene);
        mjv_freeScene(&scene);
        glfwDestroyWindow(window);
        glfwTerminate();
    }
}  // namespace

int main(int argc, char** argv) {
    try {
        std::signal(SIGTERM, RequestStop);
        std::signal(SIGINT, RequestStop);
        const Args args = ParseArgs(argc, argv);
        Simulation simulation(args);
        std::cout << "[sim2sim-cpp] running " << simulation.MaxSteps() << " control steps\n";
        if (args.headless) {
            while (simulation.StepIndex() < simulation.MaxSteps() && !stop_requested) {
                simulation.Step();
            }

            std::cout << std::fixed << std::setprecision(9)
                      << "[sim2sim-cpp] done steps=" << simulation.StepIndex()
                      << " pelvis_z=" << simulation.PelvisZ()
                      << " min_pelvis_z=" << simulation.MinPelvisZ()
                      << " joint_pos_l1=" << simulation.JointPositionL1()
                      << " joint_vel_l1=" << simulation.JointVelocityL1()
                      << " action_l1=" << simulation.ActionL1()
                      << " aux_valid_steps=" << simulation.AuxValidSteps()
                      << " inekf_corrections=" << simulation.InEkfCorrections()
                      << " inekf_velocity_rmse_mps=" << simulation.InEkfVelocityRmse() << '\n';
        } else {
            RunViewer(simulation, args.realtime);
        }

        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[error] " << error.what() << '\n';
        return 1;
    }
}
