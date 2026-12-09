#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include <omp.h>

namespace fs = std::filesystem;

// ============================================================
// 1. 全局参数
// ============================================================
int L = 100;
int N = L * L;

const int T_RELAX = 3000;
const int T_MEASURE = 30000;
const int T_MAX = T_RELAX + T_MEASURE;
const int REALIZATION = 20;

const double RECOVERY_RATE = 0.5;

// 爆发判据：20 次 realization 合并后的稳态平均感染密度
// 首次满足 avg_rho >= 0.002 的 mu 视为候选爆发阈值。
const double OUTBREAK_RHO_THRESHOLD = 0.002;

// 辅助指标：单次 realization 的 avg_rho >= 0.002 记为一次爆发，
// Pout 为 20 次 realization 中的爆发比例。
const double OUTBREAK_PROB_THRESHOLD = 0.50;

// 与原程序保持一致：完全灭绝时随机重新感染一个节点。
// 若以后研究真正吸收态，可改为 false。
const bool RESEED_ON_EXTINCTION = true;

// 用户指定扫描策略：
// 1) 1.0~2.0，步长 0.1 粗扫
// 2) 在首次跨越 rho=0.002 的 0.1 区间内，步长 0.01 细扫
// 3) 在首次跨越 rho=0.002 的 0.01 区间内，步长 0.001 精扫
const double MU_MIN = 1.0;
const double MU_MAX = 2.0;
const double COARSE_STEP = 0.1;
const double MEDIUM_STEP = 0.01;
const double FINE_STEP = 0.001;

// 所有尺度初始阈值完成后：
// 从当前阈值向前（更小 mu）每批复核 5 个点，步长仍为 0.001。
// 若这 5 点中出现 rho>=0.002，则把其中最小的爆发 mu 更新为新阈值，
// 再从新阈值向前复核 5 点；直到某一批 5 点全部 rho<0.002。
const int VERIFY_POINTS_PER_ROUND = 5;

const std::string BASE_OUTPUT_DIR = "sis_lattice_outbreak_recursive_verify";
const bool ENABLE_PROGRESS_OUTPUT = true;

// ============================================================
// 2. 基础工具
// ============================================================
std::string format_double(double x, int digits = 6) {
    if (std::isnan(x)) return "nan";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(digits) << x;
    return oss.str();
}

std::string sigma_folder_name(double sigma) {
    if (std::abs(sigma) < 1e-15) return "sigma_0";
    if (std::abs(sigma - 1.0 / 3.0) < 1e-12) return "sigma_0p333";
    std::string s = format_double(sigma, 6);
    std::replace(s.begin(), s.end(), '.', 'p');
    return "sigma_" + s;
}

double compute_mean(const std::vector<double>& values) {
    if (values.empty()) return std::numeric_limits<double>::quiet_NaN();
    return std::accumulate(values.begin(), values.end(), 0.0) /
           static_cast<double>(values.size());
}

double compute_std(const std::vector<double>& values, double mean_value) {
    if (values.size() <= 1) return 0.0;
    double s = 0.0;
    for (double x : values) {
        double d = x - mean_value;
        s += d * d;
    }
    return std::sqrt(s / static_cast<double>(values.size() - 1));
}

double compute_min(const std::vector<double>& values) {
    return values.empty() ? 0.0 : *std::min_element(values.begin(), values.end());
}

double compute_max(const std::vector<double>& values) {
    return values.empty() ? 0.0 : *std::max_element(values.begin(), values.end());
}

// 把 mu 固定到 0.001 网格，减少浮点误差。
double round_mu_001(double x) {
    return std::round(x * 1000.0) / 1000.0;
}

struct RunningStats {
    long long n = 0;
    double mean = 0.0;
    double M2 = 0.0;

    void add(double x) {
        ++n;
        double delta = x - mean;
        mean += delta / static_cast<double>(n);
        double delta2 = x - mean;
        M2 += delta * delta2;
    }

    double get_mean() const {
        return n > 0 ? mean : std::numeric_limits<double>::quiet_NaN();
    }

    double get_std() const {
        if (n <= 1) return 0.0;
        return std::sqrt(M2 / static_cast<double>(n - 1));
    }

    // 合并另一个 RunningStats，用于把不同 realization 的时间序列统计量汇总。
    void merge(const RunningStats& other) {
        if (other.n == 0) return;
        if (n == 0) {
            *this = other;
            return;
        }

        const long long n_total = n + other.n;
        const double delta = other.mean - mean;
        mean += delta * static_cast<double>(other.n) / static_cast<double>(n_total);
        M2 += other.M2
            + delta * delta
            * static_cast<double>(n) * static_cast<double>(other.n)
            / static_cast<double>(n_total);
        n = n_total;
    }
};

// ============================================================
// 3. 二维周期 lattice 邻居
// ============================================================
std::vector<std::array<int, 4>> build_neighbors(int lattice_size) {
    std::vector<std::array<int, 4>> neighbors;
    neighbors.reserve(lattice_size * lattice_size);

    for (int i = 0; i < lattice_size; ++i) {
        for (int j = 0; j < lattice_size; ++j) {
            int up    = ((i - 1 + lattice_size) % lattice_size) * lattice_size + j;
            int down  = ((i + 1) % lattice_size) * lattice_size + j;
            int left  = i * lattice_size + (j - 1 + lattice_size) % lattice_size;
            int right = i * lattice_size + (j + 1) % lattice_size;
            neighbors.push_back({up, down, left, right});
        }
    }
    return neighbors;
}

// ============================================================
// 4. Ri 分布
// ============================================================
std::vector<double> uniform_shift_to_target_mean(
    const std::vector<double>& data,
    double target_mean,
    double& applied_shift)
{
    std::vector<double> shifted = data;
    double current_mean = compute_mean(data);
    applied_shift = target_mean - current_mean;
    for (double& x : shifted) x += applied_shift;
    return shifted;
}

bool all_within_bounds(
    const std::vector<double>& data,
    double lower,
    double upper,
    double tol = 1e-12)
{
    for (double x : data) {
        if (x < lower - tol || x > upper + tol) return false;
    }
    return true;
}

std::vector<double> generate_R_base(
    int n,
    double sigma,
    std::mt19937_64& rng,
    double base_mu = 1.0,
    double half_width = 1.0,
    int max_retry = 1000)
{
    if (std::abs(sigma) < 1e-15) {
        return std::vector<double>(n, base_mu);
    }

    const double lower = base_mu - half_width;
    const double upper = base_mu + half_width;
    std::normal_distribution<double> dist(base_mu, sigma);

    for (int attempt = 1; attempt <= max_retry; ++attempt) {
        std::vector<double> samples;
        samples.reserve(n);

        while (static_cast<int>(samples.size()) < n) {
            double x = dist(rng);
            if (x >= lower && x <= upper) samples.push_back(x);
        }

        double shift = 0.0;
        auto shifted = uniform_shift_to_target_mean(samples, base_mu, shift);

        if (all_within_bounds(shifted, lower, upper)) {
            std::cout << "[Ri] L=" << L
                      << " sigma=" << sigma
                      << " 生成成功，attempt=" << attempt
                      << " shift=" << std::setprecision(12) << shift << "\n";
            return shifted;
        }
    }

    throw std::runtime_error(
        "无法生成满足 [0,2] 且均值严格为 1 的 Ri 分布，sigma=" +
        std::to_string(sigma));
}

std::vector<double> shift_R_to_mu(
    const std::vector<double>& base,
    double mu,
    double half_width = 1.0)
{
    const double shift = mu - 1.0;
    const double lower = mu - half_width;
    const double upper = mu + half_width;

    std::vector<double> values = base;
    for (double& x : values) {
        x += shift;
        if (x < lower - 1e-12 || x > upper + 1e-12) {
            throw std::runtime_error("Ri 平移后越界，mu=" + std::to_string(mu));
        }
    }
    return values;
}

void save_Ri_distribution(const fs::path& out, const std::vector<double>& R_base) {
    fs::path dir = out / "Ri_distribution";
    fs::create_directories(dir);

    std::vector<double> sorted = R_base;
    std::sort(sorted.begin(), sorted.end());

    std::ofstream f(dir / "Ri_values.csv");
    f << "rank,Ri_base\n";
    for (size_t i = 0; i < sorted.size(); ++i) {
        f << i << "," << std::setprecision(12) << sorted[i] << "\n";
    }
}

// ============================================================
// 5. SIS 仿真
// ============================================================
struct SimulationResult {
    double overall_avg_rho = std::numeric_limits<double>::quiet_NaN();
    double overall_std_rho_all_points = std::numeric_limits<double>::quiet_NaN();
    double std_avg_rho_across_realizations = std::numeric_limits<double>::quiet_NaN();
    double outbreak_probability = std::numeric_limits<double>::quiet_NaN();

    std::vector<double> realization_avg_rho;
    std::vector<double> realization_std_rho;
};

// 单个 realization 的结果。
// 之所以单独拆出来，是为了把 (mu, realization) 作为 OpenMP 的最小并行任务。
struct SingleRealizationResult {
    double avg_rho = std::numeric_limits<double>::quiet_NaN();
    double std_rho = std::numeric_limits<double>::quiet_NaN();
    RunningStats time_stats;
};

// 运行一个 mu 下的一次 realization。
// 保持与原模型一致：
// 1) 初态全感染；
// 2) 每次 realization 重新 shuffle Ri 与节点的匹配；
// 3) 同步更新：所有感染/恢复判断只读取旧 state，统一写入 new_state；
// 4) 若完全灭绝且 RESEED_ON_EXTINCTION=true，则随机重新放入一个感染节点。
//
// 性能优化：每个时间步把“感染/恢复 + 感染节点计数”合并到一次主要节点遍历中，
// 不再像旧版那样反复遍历 N 个节点。
SingleRealizationResult run_one_realization(
    const std::vector<double>& R_base,
    double mu,
    double recovery_rate,
    const std::vector<std::array<int, 4>>& neighbors,
    std::mt19937_64& rng)
{
    SingleRealizationResult out;

    std::uniform_real_distribution<double> uni01(0.0, 1.0);
    std::uniform_int_distribution<int> rand_node(0, N - 1);

    // 每次 realization 都重新随机匹配 Ri 与节点。
    std::vector<double> R_perm = R_base;
    std::shuffle(R_perm.begin(), R_perm.end(), rng);

    // 不额外构造 shift_R_to_mu 后的大数组：
    // Ri(mu) = Ri_base + (mu - 1)，直接在 lambda 中完成平移。
    const double mu_shift = mu - 1.0;
    std::vector<double> lambdas(N);
    for (int i = 0; i < N; ++i) {
        const double Ri = R_perm[i] + mu_shift;
        lambdas[i] = Ri * recovery_rate / 4.0;
    }

    std::vector<unsigned char> state(N, 1);
    std::vector<unsigned char> new_state(N, 0);

    int infected_count = N;
    RunningStats one_stats;

    for (int t = 0; t < T_MAX; ++t) {
        if (infected_count == 0 && RESEED_ON_EXTINCTION) {
            state[rand_node(rng)] = 1;
            infected_count = 1;
        }

        int infected_next = 0;

        // 同步更新：只读 state，只写 new_state。
        for (int i = 0; i < N; ++i) {
            unsigned char next_value = 0;

            if (state[i] == 1) {
                // 当前感染节点以 recovery_rate 恢复；否则保持感染。
                if (uni01(rng) >= recovery_rate) {
                    next_value = 1;
                }
            } else {
                // 当前易感节点由 4 个邻居感染。
                int infected_neighbors = 0;
                infected_neighbors += state[neighbors[i][0]];
                infected_neighbors += state[neighbors[i][1]];
                infected_neighbors += state[neighbors[i][2]];
                infected_neighbors += state[neighbors[i][3]];

                if (infected_neighbors > 0) {
                    const double prob =
                        1.0 - std::pow(1.0 - lambdas[i], infected_neighbors);
                    if (uni01(rng) < prob) {
                        next_value = 1;
                    }
                }
            }

            new_state[i] = next_value;
            infected_next += static_cast<int>(next_value);
        }

        state.swap(new_state);
        infected_count = infected_next;

        if (t >= T_RELAX) {
            const double rho =
                static_cast<double>(infected_count) / static_cast<double>(N);
            one_stats.add(rho);
        }
    }

    out.avg_rho = one_stats.get_mean();
    out.std_rho = one_stats.get_std();
    out.time_stats = one_stats;
    return out;
}

// ============================================================
// 6. mu 扫描与阈值工具
// ============================================================
struct MuScanOutput {
    double mu = 0.0;
    SimulationResult result;
};

std::vector<double> make_mu_list(double start, double end, double step) {
    std::vector<double> values;
    if (step <= 0.0 || end < start - 1e-12) return values;

    int count = static_cast<int>(std::floor((end - start) / step + 1e-9));
    for (int i = 0; i <= count; ++i) {
        double x = start + static_cast<double>(i) * step;
        if (step <= 0.0010000001) x = round_mu_001(x);
        if (x <= end + 1e-10) values.push_back(x);
    }

    if (values.empty() || std::abs(values.back() - end) > 1e-9) {
        double x = (step <= 0.0010000001) ? round_mu_001(end) : end;
        values.push_back(x);
    }

    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end(), [](double a, double b) {
        return std::abs(a - b) < 1e-12;
    }), values.end());
    return values;
}

// ============================================================
// OpenMP 并行策略
// ============================================================
// 尺度 L 之间保持串行；一个扫描阶段内部，把
//     (mu_index, realization_index)
// 扁平化成 n_mu * REALIZATION 个独立任务。
//
// 例如 11 个 mu、每个 20 次 realization -> 220 个任务。
// 使用 schedule(dynamic,1) 后，线程完成一个任务就立即领取下一个，
// 不需要等待同一个 mu 的其他 19 次 realization。
// 只有本扫描阶段所有任务全部结束后，才汇总每个 mu 的 20 次结果，
// 因为下一层 0.01 / 0.001 扫描区间依赖这些汇总结果。
void process_mu_parallel_scan(
    const std::vector<double>& mu_values,
    const std::vector<double>& R_base,
    double sigma,
    double recovery_rate,
    const std::vector<std::array<int, 4>>& neighbors,
    std::vector<MuScanOutput>& outputs,
    int threads,
    unsigned long long seed_base,
    const std::string& stage_name)
{
    const int n_mu = static_cast<int>(mu_values.size());
    const int total_tasks = n_mu * REALIZATION;

    outputs.clear();
    outputs.resize(n_mu);
    if (n_mu == 0) return;

    // 每个 (mu, realization) 只写自己的唯一位置，因此并行写入无数据竞争。
    std::vector<SingleRealizationResult> single_results(
        static_cast<size_t>(total_tasks));

    int finished_tasks = 0;

#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
    for (int task = 0; task < total_tasks; ++task) {
        const int mu_id = task / REALIZATION;
        const int r_id  = task % REALIZATION;
        const double mu = mu_values[mu_id];

        const unsigned long long mu_key =
            static_cast<unsigned long long>(std::llround(mu * 1000000.0));
        const unsigned long long sigma_key =
            static_cast<unsigned long long>(std::llround(sigma * 1000000.0));

        // 每个 (L, sigma, mu, realization) 都有独立随机种子。
        // coarse / medium / fine 对同一个 mu 使用同一 seed_base，
        // 因此重复出现的 mu 可复现；verify 每轮使用新的 seed_base，
        // 因此是真正独立“再跑一遍”。
        const unsigned long long seed =
            seed_base
            + 1000003ULL * mu_key
            + 7919ULL * static_cast<unsigned long long>(L)
            + 104729ULL * sigma_key
            + 15485863ULL * static_cast<unsigned long long>(r_id + 1);

        std::mt19937_64 local_rng(seed);

        single_results[static_cast<size_t>(task)] = run_one_realization(
            R_base,
            mu,
            recovery_rate,
            neighbors,
            local_rng);

        if (ENABLE_PROGRESS_OUTPUT) {
            int now_finished = 0;
#pragma omp atomic capture
            now_finished = ++finished_tasks;

            // 减少多线程下的终端输出竞争：每约 5% 或最后一个任务打印一次。
            const int print_every = std::max(1, total_tasks / 20);
            if (now_finished == total_tasks || now_finished % print_every == 0) {
#pragma omp critical(progress_output)
                {
                    const double pct = 100.0 * static_cast<double>(now_finished)
                                     / static_cast<double>(total_tasks);
                    std::cout << "[" << stage_name << "] L=" << L
                              << " sigma=" << format_double(sigma, 3)
                              << " tasks=" << now_finished << "/" << total_tasks
                              << " (" << std::fixed << std::setprecision(1)
                              << pct << "%)\n";
                }
            }
        }
    }

    // 并行阶段结束后统一汇总每个 mu 的 20 次 realization。
    for (int mu_id = 0; mu_id < n_mu; ++mu_id) {
        SimulationResult sim;
        sim.realization_avg_rho.resize(REALIZATION);
        sim.realization_std_rho.resize(REALIZATION);

        RunningStats overall_stats;
        int outbreak_count = 0;

        for (int r_id = 0; r_id < REALIZATION; ++r_id) {
            const int task = mu_id * REALIZATION + r_id;
            const auto& one = single_results[static_cast<size_t>(task)];

            sim.realization_avg_rho[r_id] = one.avg_rho;
            sim.realization_std_rho[r_id] = one.std_rho;
            overall_stats.merge(one.time_stats);

            if (one.avg_rho >= OUTBREAK_RHO_THRESHOLD) {
                ++outbreak_count;
            }
        }

        sim.overall_avg_rho = overall_stats.get_mean();
        sim.overall_std_rho_all_points = overall_stats.get_std();

        const double mean_realization_rho = compute_mean(sim.realization_avg_rho);
        sim.std_avg_rho_across_realizations =
            compute_std(sim.realization_avg_rho, mean_realization_rho);

        sim.outbreak_probability =
            static_cast<double>(outbreak_count) / static_cast<double>(REALIZATION);

        outputs[mu_id].mu = mu_values[mu_id];
        outputs[mu_id].result = std::move(sim);

        if (ENABLE_PROGRESS_OUTPUT) {
            std::cout << "[" << stage_name << " result] L=" << L
                      << " sigma=" << format_double(sigma, 3)
                      << " mu=" << format_double(mu_values[mu_id], 3)
                      << " rho=" << format_double(outputs[mu_id].result.overall_avg_rho, 8)
                      << " Pout=" << format_double(outputs[mu_id].result.outbreak_probability, 3)
                      << "\n";
        }
    }

    std::sort(outputs.begin(), outputs.end(),
              [](const MuScanOutput& a, const MuScanOutput& b) {
                  return a.mu < b.mu;
              });
}

std::optional<std::pair<double, double>> find_rho_crossing_bracket(
    const std::vector<MuScanOutput>& results,
    double threshold)
{
    if (results.empty()) return std::nullopt;

    if (results.front().result.overall_avg_rho >= threshold) {
        if (results.size() == 1) {
            return std::make_pair(results.front().mu, results.front().mu);
        }
        return std::make_pair(results[0].mu, results[1].mu);
    }

    for (size_t i = 1; i < results.size(); ++i) {
        if (results[i - 1].result.overall_avg_rho < threshold &&
            results[i].result.overall_avg_rho >= threshold) {
            return std::make_pair(results[i - 1].mu, results[i].mu);
        }
    }

    return std::nullopt;
}

struct ThresholdPoint {
    bool found = false;
    double mu_c = std::numeric_limits<double>::quiet_NaN();
    double rho_at_mu_c = std::numeric_limits<double>::quiet_NaN();
    double outbreak_prob_at_mu_c = std::numeric_limits<double>::quiet_NaN();
    double mu_before = std::numeric_limits<double>::quiet_NaN();
    double rho_before = std::numeric_limits<double>::quiet_NaN();
};

ThresholdPoint find_first_rho_threshold(
    const std::vector<MuScanOutput>& results,
    double threshold)
{
    ThresholdPoint out;
    for (size_t i = 0; i < results.size(); ++i) {
        if (results[i].result.overall_avg_rho >= threshold) {
            out.found = true;
            out.mu_c = results[i].mu;
            out.rho_at_mu_c = results[i].result.overall_avg_rho;
            out.outbreak_prob_at_mu_c = results[i].result.outbreak_probability;
            if (i > 0) {
                out.mu_before = results[i - 1].mu;
                out.rho_before = results[i - 1].result.overall_avg_rho;
            }
            return out;
        }
    }
    return out;
}

// 复核批次中找“最小的、仍满足 rho>=0.002 的 mu”。
ThresholdPoint find_lowest_outbreak_in_verify_batch(
    const std::vector<MuScanOutput>& results,
    double threshold)
{
    ThresholdPoint out;
    for (size_t i = 0; i < results.size(); ++i) {
        if (results[i].result.overall_avg_rho >= threshold) {
            out.found = true;
            out.mu_c = results[i].mu;
            out.rho_at_mu_c = results[i].result.overall_avg_rho;
            out.outbreak_prob_at_mu_c = results[i].result.outbreak_probability;
            if (i > 0) {
                out.mu_before = results[i - 1].mu;
                out.rho_before = results[i - 1].result.overall_avg_rho;
            }
            return out;
        }
    }
    return out;
}

double find_first_probability_threshold(
    const std::vector<MuScanOutput>& results,
    double threshold)
{
    for (const auto& x : results) {
        if (x.result.outbreak_probability >= threshold) return x.mu;
    }
    return std::numeric_limits<double>::quiet_NaN();
}

// ============================================================
// 7. 输出
// ============================================================
void append_stage_results(
    std::ofstream& scan_file,
    std::ofstream& realization_file,
    const std::string& stage,
    const std::vector<MuScanOutput>& results)
{
    for (const auto& x : results) {
        scan_file << stage << ","
                  << std::fixed << std::setprecision(6) << x.mu << ","
                  << std::setprecision(12) << x.result.overall_avg_rho << ","
                  << x.result.overall_std_rho_all_points << ","
                  << x.result.std_avg_rho_across_realizations << ","
                  << x.result.outbreak_probability << "\n";

        for (size_t r = 0; r < x.result.realization_avg_rho.size(); ++r) {
            double rho_r = x.result.realization_avg_rho[r];
            realization_file << stage << ","
                             << std::fixed << std::setprecision(6) << x.mu << ","
                             << (r + 1) << ","
                             << std::setprecision(12) << rho_r << ","
                             << (rho_r >= OUTBREAK_RHO_THRESHOLD ? 1 : 0) << "\n";
        }
    }
}

void write_threshold_file(
    const fs::path& path,
    int L_value,
    int N_value,
    double sigma,
    const ThresholdPoint& point,
    const std::string& label)
{
    std::ofstream f(path);
    f << "label,L,N,sigma,rho_threshold,mu_c,rho_at_mu_c,outbreak_probability_at_mu_c,mu_before,rho_before\n";
    f << label << ","
      << L_value << "," << N_value << ","
      << std::setprecision(12) << sigma << ","
      << OUTBREAK_RHO_THRESHOLD << ",";

    if (point.found) {
        f << point.mu_c << ","
          << point.rho_at_mu_c << ","
          << point.outbreak_prob_at_mu_c << ","
          << point.mu_before << ","
          << point.rho_before << "\n";
    } else {
        f << "nan,nan,nan,nan,nan\n";
    }
}

// ============================================================
// 8. 初始三级扫描
// ============================================================
struct ScaleThresholdSummary {
    int L_value = 0;
    int N_value = 0;
    double sigma = 0.0;

    ThresholdPoint initial_threshold;
    ThresholdPoint final_threshold;

    double mu_c_prob50_initial = std::numeric_limits<double>::quiet_NaN();

    int verify_rounds = 0;
    bool threshold_changed = false;
    std::string initial_status = "not_found";
    std::string final_status = "not_verified";
};

struct ScaleExperimentRecord {
    ScaleThresholdSummary summary;
    std::vector<double> R_base;
    unsigned long long initial_seed_base = 0ULL;
};

ScaleExperimentRecord process_one_scale_sigma_initial(
    int L_value,
    double sigma,
    int threads,
    std::mt19937_64& base_rng,
    unsigned long long seed_base)
{
    L = L_value;
    N = L * L;

    auto neighbors = build_neighbors(L);

    fs::path out = fs::path(BASE_OUTPUT_DIR) /
                   ("L_" + std::to_string(L)) /
                   sigma_folder_name(sigma);
    fs::create_directories(out);

    std::cout << "\n============================================================\n";
    std::cout << "初始爆发点搜索: L=" << L
              << " N=" << N
              << " sigma=" << sigma << "\n";
    std::cout << "爆发判据: avg_rho >= " << OUTBREAK_RHO_THRESHOLD << "\n";
    std::cout << "扫描: 1.0~2.0@0.1 -> 0.01 -> 0.001\n";
    std::cout << "============================================================\n";

    ScaleExperimentRecord record;
    record.summary.L_value = L;
    record.summary.N_value = N;
    record.summary.sigma = sigma;
    record.initial_seed_base = seed_base;

    record.R_base = generate_R_base(N, sigma, base_rng);
    save_Ri_distribution(out, record.R_base);

    std::cout << "Ri: mean=" << std::setprecision(12) << compute_mean(record.R_base)
              << " std=" << compute_std(record.R_base, compute_mean(record.R_base))
              << " min=" << compute_min(record.R_base)
              << " max=" << compute_max(record.R_base) << "\n";

    std::ofstream scan_file(out / "mu_scan_all.csv");
    std::ofstream realization_file(out / "realization_rho.csv");
    if (!scan_file.is_open() || !realization_file.is_open()) {
        throw std::runtime_error("无法创建输出文件: " + out.string());
    }

    scan_file << "stage,mu,avg_rho,std_rho_all_points,std_avg_rho_across_realizations,outbreak_probability\n";
    realization_file << "stage,mu,realization,avg_rho,is_outbreak\n";

    // ---------- Stage 1: coarse 1.0~2.0, step=0.1 ----------
    auto coarse_mu = make_mu_list(MU_MIN, MU_MAX, COARSE_STEP);
    std::vector<MuScanOutput> coarse_results;
    process_mu_parallel_scan(
        coarse_mu, record.R_base, sigma, RECOVERY_RATE,
        neighbors, coarse_results, threads,
        seed_base, "coarse");
    append_stage_results(scan_file, realization_file, "coarse", coarse_results);

    auto coarse_bracket = find_rho_crossing_bracket(
        coarse_results, OUTBREAK_RHO_THRESHOLD);

    if (!coarse_bracket.has_value()) {
        std::cout << "[警告] 1.0~2.0 粗扫范围内没有找到 rho=0.002 跨越。\n";
        record.summary.initial_status = "no_coarse_crossing";
        return record;
    }

    std::cout << "粗扫定位: ["
              << format_double(coarse_bracket->first, 3) << ", "
              << format_double(coarse_bracket->second, 3) << "]\n";

    // ---------- Stage 2: 0.01 ----------
    auto medium_mu = make_mu_list(
        coarse_bracket->first,
        coarse_bracket->second,
        MEDIUM_STEP);

    std::vector<MuScanOutput> medium_results;
    process_mu_parallel_scan(
        medium_mu, record.R_base, sigma, RECOVERY_RATE,
        neighbors, medium_results, threads,
        seed_base, "medium");
    append_stage_results(scan_file, realization_file, "medium", medium_results);

    auto medium_bracket = find_rho_crossing_bracket(
        medium_results, OUTBREAK_RHO_THRESHOLD);

    if (!medium_bracket.has_value()) {
        std::cout << "[警告] 0.01 扫描没有找到稳定跨越。\n";
        record.summary.initial_status = "no_medium_crossing";
        return record;
    }

    std::cout << "0.01 扫描定位: ["
              << format_double(medium_bracket->first, 3) << ", "
              << format_double(medium_bracket->second, 3) << "]\n";

    // ---------- Stage 3: 0.001 ----------
    auto fine_mu = make_mu_list(
        medium_bracket->first,
        medium_bracket->second,
        FINE_STEP);

    std::vector<MuScanOutput> fine_results;
    process_mu_parallel_scan(
        fine_mu, record.R_base, sigma, RECOVERY_RATE,
        neighbors, fine_results, threads,
        seed_base, "fine");
    append_stage_results(scan_file, realization_file, "fine", fine_results);

    record.summary.initial_threshold = find_first_rho_threshold(
        fine_results, OUTBREAK_RHO_THRESHOLD);
    record.summary.final_threshold = record.summary.initial_threshold;
    record.summary.mu_c_prob50_initial = find_first_probability_threshold(
        fine_results, OUTBREAK_PROB_THRESHOLD);

    if (record.summary.initial_threshold.found) {
        record.summary.initial_status = "found";
        write_threshold_file(
            out / "outbreak_threshold_initial.csv",
            L, N, sigma,
            record.summary.initial_threshold,
            "initial");

        std::cout << "\n>>> 初始阈值: L=" << L
                  << " sigma=" << sigma
                  << " mu_c=" << format_double(record.summary.initial_threshold.mu_c, 3)
                  << " rho=" << format_double(record.summary.initial_threshold.rho_at_mu_c, 8)
                  << "\n";
    } else {
        record.summary.initial_status = "no_fine_threshold";
        std::cout << "[警告] 0.001 精扫中没有找到最终初始阈值。\n";
    }

    return record;
}

// ============================================================
// 9. 所有尺度完成后的递归向前 5 点复核
// ============================================================
void verify_one_record_recursively(
    ScaleExperimentRecord& record,
    int threads,
    unsigned long long verify_seed_root)
{
    auto& s = record.summary;
    if (!s.initial_threshold.found) {
        s.final_status = "skip_no_initial_threshold";
        return;
    }

    L = s.L_value;
    N = s.N_value;
    const double sigma = s.sigma;

    auto neighbors = build_neighbors(L);

    fs::path out = fs::path(BASE_OUTPUT_DIR) /
                   ("L_" + std::to_string(L)) /
                   sigma_folder_name(sigma);

    // 追加到初始扫描文件中，便于所有结果统一查看。
    std::ofstream scan_file(out / "mu_scan_all.csv", std::ios::app);
    std::ofstream realization_file(out / "realization_rho.csv", std::ios::app);
    std::ofstream verify_file(out / "threshold_verify_history.csv");

    if (!scan_file.is_open() || !realization_file.is_open() || !verify_file.is_open()) {
        throw std::runtime_error("无法创建/追加复核输出文件: " + out.string());
    }

    verify_file << "round,old_mu_c,checked_mu,avg_rho,outbreak_probability,is_outbreak\n";

    ThresholdPoint current = s.initial_threshold;
    int round = 0;

    std::cout << "\n############################################################\n";
    std::cout << "开始阈值递归复核: L=" << L
              << " sigma=" << sigma
              << " initial_mu_c=" << format_double(current.mu_c, 3) << "\n";
    std::cout << "每轮向前检查 " << VERIFY_POINTS_PER_ROUND
              << " 个点，step=" << FINE_STEP << "\n";
    std::cout << "############################################################\n";

    while (true) {
        ++round;

        std::vector<double> verify_mu;
        verify_mu.reserve(VERIFY_POINTS_PER_ROUND);

        for (int k = 1; k <= VERIFY_POINTS_PER_ROUND; ++k) {
            double x = round_mu_001(current.mu_c - k * FINE_STEP);
            if (x < MU_MIN - 1e-12) continue;
            verify_mu.push_back(x);
        }

        std::sort(verify_mu.begin(), verify_mu.end());
        verify_mu.erase(std::unique(verify_mu.begin(), verify_mu.end(), [](double a, double b) {
            return std::abs(a - b) < 1e-12;
        }), verify_mu.end());

        if (verify_mu.empty()) {
            s.final_status = "reached_mu_min";
            break;
        }

        const double old_mu_c = current.mu_c;

        // 每一轮使用独立 seed；即使与上一轮有重叠 mu，也会真正重新模拟。
        unsigned long long round_seed = verify_seed_root
            + 100000000000ULL * static_cast<unsigned long long>(L)
            + 100000000ULL * static_cast<unsigned long long>(std::llround(sigma * 1000000.0))
            + 1000003ULL * static_cast<unsigned long long>(round);

        std::vector<MuScanOutput> verify_results;
        std::string stage_name = "verify_r" + std::to_string(round);

        process_mu_parallel_scan(
            verify_mu, record.R_base, sigma, RECOVERY_RATE,
            neighbors, verify_results, threads,
            round_seed, stage_name);

        append_stage_results(
            scan_file, realization_file,
            stage_name, verify_results);

        for (const auto& x : verify_results) {
            verify_file
                << round << ","
                << std::fixed << std::setprecision(6) << old_mu_c << ","
                << x.mu << ","
                << std::setprecision(12) << x.result.overall_avg_rho << ","
                << x.result.outbreak_probability << ","
                << (x.result.overall_avg_rho >= OUTBREAK_RHO_THRESHOLD ? 1 : 0)
                << "\n";
        }
        verify_file.flush();

        ThresholdPoint lower_candidate = find_lowest_outbreak_in_verify_batch(
            verify_results, OUTBREAK_RHO_THRESHOLD);

        if (!lower_candidate.found) {
            // 用户要求：若这一轮向前 5 点没有出现新的阈值，就结束。
            if (verify_results.size() == static_cast<size_t>(VERIFY_POINTS_PER_ROUND)) {
                s.final_status = "stable_5_points_below_threshold";
            } else {
                s.final_status = "stable_until_mu_min";
            }
            break;
        }

        // 这一批中出现更低 mu 仍然爆发：取最小的爆发 mu 为新阈值。
        current = lower_candidate;
        s.threshold_changed = true;

        std::cout << ">>> 复核第 " << round << " 轮发现更低爆发点："
                  << format_double(old_mu_c, 3)
                  << " -> " << format_double(current.mu_c, 3)
                  << "，继续向前检查 5 点。\n";

        if (current.mu_c <= MU_MIN + 1e-12) {
            s.final_status = "threshold_reached_mu_min";
            break;
        }
    }

    s.verify_rounds = round;
    s.final_threshold = current;

    write_threshold_file(
        out / "outbreak_threshold_final.csv",
        L, N, sigma,
        s.final_threshold,
        "final");

    std::cout << ">>> 最终阈值: L=" << L
              << " sigma=" << sigma
              << " initial=" << format_double(s.initial_threshold.mu_c, 3)
              << " final=" << format_double(s.final_threshold.mu_c, 3)
              << " rounds=" << s.verify_rounds
              << " status=" << s.final_status << "\n";
}

// ============================================================
// 10. 总实验：先全部初扫，再全部递归复核
// ============================================================
void process_scale_experiment(std::mt19937_64& rng) {
    int threads = 1;
    std::cout << "请输入 OpenMP 并行线程数量（推荐服务器核心数，如 22）: ";
    std::cin >> threads;
    if (!std::cin || threads < 1) threads = 1;

    // 加入 L=100、192、320。
    const std::vector<int> L_list = {
        16, 32, 64, 100, 128, 192, 256, 320
    };

    const std::vector<double> sigma_list = {
        0.0,
        1.0 / 3.0
    };

    fs::create_directories(BASE_OUTPUT_DIR);

    std::vector<ScaleExperimentRecord> records;
    records.reserve(L_list.size() * sigma_list.size());

    unsigned long long initial_seed_base = 123456789ULL;

    // --------------------------------------------------------
    // Phase A：尺度之间串行；每个尺度内部 (mu, realization) 扁平动态并行。
    // --------------------------------------------------------
    for (int L_value : L_list) {
        for (double sigma : sigma_list) {
            auto record = process_one_scale_sigma_initial(
                L_value, sigma, threads, rng, initial_seed_base);
            records.push_back(std::move(record));
            initial_seed_base += 1000000000ULL;
        }
    }

    // 初始阈值总表
    {
        std::ofstream f(fs::path(BASE_OUTPUT_DIR) / "outbreak_threshold_initial_summary.csv");
        f << "L,N,sigma,rho_threshold,initial_mu_c,rho_at_initial_mu_c,"
             "outbreak_probability_at_initial_mu_c,mu_before,rho_before,mu_c_prob50_initial,status\n";

        for (const auto& record : records) {
            const auto& s = record.summary;
            f << s.L_value << ","
              << s.N_value << ","
              << std::setprecision(12) << s.sigma << ","
              << OUTBREAK_RHO_THRESHOLD << ",";

            if (s.initial_threshold.found) {
                f << s.initial_threshold.mu_c << ","
                  << s.initial_threshold.rho_at_mu_c << ","
                  << s.initial_threshold.outbreak_prob_at_mu_c << ","
                  << s.initial_threshold.mu_before << ","
                  << s.initial_threshold.rho_before << ","
                  << s.mu_c_prob50_initial << ","
                  << s.initial_status << "\n";
            } else {
                f << "nan,nan,nan,nan,nan,nan,"
                  << s.initial_status << "\n";
            }
        }
    }

    std::cout << "\n============================================================\n";
    std::cout << "所有尺度初始阈值扫描已经完成。现在开始统一递归复核。\n";
    std::cout << "复核规则：当前 mu_c 前 5 个 0.001 点重新独立模拟；"
                 "发现更低爆发点则更新并继续。\n";
    std::cout << "============================================================\n";

    // --------------------------------------------------------
    // Phase B：所有初扫结束后，再逐个阈值递归向前验证。
    // --------------------------------------------------------
    const unsigned long long verify_seed_root = 987654321012345ULL;
    for (auto& record : records) {
        verify_one_record_recursively(record, threads, verify_seed_root);
    }

    // 最终阈值总表
    {
        std::ofstream f(fs::path(BASE_OUTPUT_DIR) / "outbreak_threshold_final_summary.csv");
        f << "L,N,sigma,rho_threshold,initial_mu_c,final_mu_c,"
             "rho_at_final_mu_c,outbreak_probability_at_final_mu_c,"
             "verify_rounds,threshold_changed,initial_status,final_status\n";

        for (const auto& record : records) {
            const auto& s = record.summary;
            f << s.L_value << ","
              << s.N_value << ","
              << std::setprecision(12) << s.sigma << ","
              << OUTBREAK_RHO_THRESHOLD << ",";

            if (s.initial_threshold.found) {
                f << s.initial_threshold.mu_c << ",";
            } else {
                f << "nan,";
            }

            if (s.final_threshold.found) {
                f << s.final_threshold.mu_c << ","
                  << s.final_threshold.rho_at_mu_c << ","
                  << s.final_threshold.outbreak_prob_at_mu_c << ",";
            } else {
                f << "nan,nan,nan,";
            }

            f << s.verify_rounds << ","
              << (s.threshold_changed ? 1 : 0) << ","
              << s.initial_status << ","
              << s.final_status << "\n";
        }
    }

    std::cout << "\n所有初扫与递归复核全部完成。\n";
    std::cout << "初始阈值总表: "
              << (fs::path(BASE_OUTPUT_DIR) / "outbreak_threshold_initial_summary.csv").string()
              << "\n";
    std::cout << "最终阈值总表: "
              << (fs::path(BASE_OUTPUT_DIR) / "outbreak_threshold_final_summary.csv").string()
              << "\n";
}

// ============================================================
// 11. main
// ============================================================
int main() {
    try {
        std::random_device rd;
        std::mt19937_64 rng(rd());

        process_scale_experiment(rng);

        std::cout << "All outbreak-threshold experiments finished.\n";
    }
    catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
