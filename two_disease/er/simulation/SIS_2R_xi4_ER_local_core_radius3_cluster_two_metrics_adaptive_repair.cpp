#ifdef _MSC_VER
#pragma execution_character_set("utf-8")
#endif

#include <algorithm>
#include <cmath>
#include <cctype>
#include <climits>
#include <clocale>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#include <windows.h>
#endif

namespace fs = std::filesystem;

// ============================================================
// 双疾病 ER 网络：xi=4，三阶局部活跃核心团簇两指标扫描版
//
// 主要规则：
// 1) 固定 xi=4；
// 2) 默认同时处理 outbreak / extinction，可用环境变量
//    SIS_BRANCH_MODE=outbreak|extinction|both 控制；
// 3) 每个 group/branch 分别读取旧 avg_all_mu.csv；
// 4) 只使用旧表中已有且 0.70 <= mu <= 1.00 的 mu，保持旧表原有精度；
// 5) 每张旧表分别寻找第一个感染密度非零的 mu_c；
// 6) mu < mu_c 固定尝试20次，mu >= mu_c 固定尝试50次；
// 7) 每次尝试不因失败而立即补跑，只把成功完成的尝试纳入平均；
// 8) 每次成功尝试在后30000步计算节点AB占据率；
// 9) 对每个节点使用包含自身的三阶拓扑邻域，所有节点均保留；
// 10) 局部AB密度 > 0.03 定义为活跃核心节点；
// 11) 在ER原始边上计算最大活跃核心团簇和活跃核心团簇数量；
// 12) 真实零值保留；只有前后点有成功结果而中间点无成功尝试时补跑，最多3轮；
// 13) OpenMP 按 mu 点并行，最大24个并行点。
// ============================================================

void configure_console_encoding() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    if (!std::setlocale(LC_ALL, ".UTF-8")) {
        std::setlocale(LC_ALL, "C.UTF-8");
    }
}

// ===============================
// 基本参数
// ===============================
// ER 网络节点数
const int N = 10000;

// 使用固定边数 G(N,M) 构造简单无向 ER 网络：
// M = round(N * ER_MEAN_DEGREE / 2)，因此实际平均度为 4。
const double ER_MEAN_DEGREE = 4.0;

// 固定网络随机种子：所有 mu、group 和 branch 共用同一张 ER 网络。
const unsigned long long ER_NETWORK_SEED = 20240508ULL;
const int T_RELAX = 10000;
const int T_MEASURE = 30000;
const int T_MAX = T_RELAX + T_MEASURE;
const double RECOVERY_RATE = 0.5;

const double TARGET_XI = 4.0;
const double MU_SCAN_MIN = 0.70;
const double MU_SCAN_MAX = 1.00;
const double POSITIVE_DENSITY_EPS = 1e-12;

// ER局部定义：包含中心节点的三阶拓扑邻域，全部节点保留。
const int LOCAL_RADIUS = 3;
const double ETA_AB = 0.03;

const int LOOPS_BEFORE_THRESHOLD = 20;
const int LOOPS_AT_OR_AFTER_THRESHOLD = 50;
const int MAX_REPAIR_ROUNDS = 3;
const int AUTO_MAX_PARALLEL_POINTS = 24;

const std::string old_result_root_dir = "sis_double_er_k4_mu_output";
const std::string output_root_dir = "sis_double_er_xi4_local_core_radius3_cluster_metrics_output";

const fs::path sigma0_input_dir = "scan_mu_truncnorm_sigma_0";
const fs::path uniform_input_dir = "uniform";

const unsigned long long AUTO_UNIFORM_BASE_SEED = 20260515ULL;
const double AUTO_UNIFORM_BASE_MU = 1.0;
const double AUTO_UNIFORM_HALF_WIDTH = 0.5;

const bool FIX_SIMULATION_SEED = false;
const unsigned long long SIMULATION_SEED = 20240509ULL;

// ===============================
// 字符串与路径工具
// ===============================
std::string trim(const std::string& s) {
    const char* whitespace = " \t\n\r\f\v";
    size_t start = s.find_first_not_of(whitespace);
    if (start == std::string::npos) return "";
    size_t end = s.find_last_not_of(whitespace);
    return s.substr(start, end - start + 1);
}

std::string to_lower_copy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

std::vector<std::string> split(const std::string& s, char delim) {
    std::vector<std::string> tokens;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, delim)) tokens.push_back(trim(item));
    return tokens;
}

std::vector<std::string> split_csv_simple(const std::string& line) {
    return split(line, ',');
}

int find_column_index(const std::vector<std::string>& header_parts, const std::string& column_name) {
    for (size_t i = 0; i < header_parts.size(); ++i) {
        if (trim(header_parts[i]) == column_name) return static_cast<int>(i);
    }
    return -1;
}

bool is_mu_in_scan_range(double mu) {
    return std::isfinite(mu)
        && mu >= MU_SCAN_MIN - 1e-10
        && mu <= MU_SCAN_MAX + 1e-10;
}

std::string format_double_trimmed(double value, int precision = 12) {
    if (!std::isfinite(value)) return "NaN";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << value;
    std::string s = oss.str();
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
    return s.empty() ? "0" : s;
}

std::string format_mu(double mu) {
    return format_double_trimmed(mu, 6);
}

std::string token_from_double(double value) {
    std::string token = format_double_trimmed(value, 6);
    std::replace(token.begin(), token.end(), '.', 'p');
    std::replace(token.begin(), token.end(), '-', 'm');
    return token;
}

std::string current_time_string() {
    std::time_t now = std::time(nullptr);
    std::tm tm_value{};
#ifdef _WIN32
    localtime_s(&tm_value, &now);
#else
    localtime_r(&now, &tm_value);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm_value, "%Y-%m-%d %H:%M:%S");
    return oss.str();
}

unsigned long long fnv1a_hash64(const std::string& s) {
    unsigned long long h = 1469598103934665603ULL;
    for (unsigned char c : s) {
        h ^= static_cast<unsigned long long>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

unsigned long long make_seed(int point_index, int attempt_serial, const std::string& tag) {
    if (FIX_SIMULATION_SEED) {
        std::ostringstream oss;
        oss << SIMULATION_SEED
            << "|point=" << point_index
            << "|attempt=" << attempt_serial
            << "|tag=" << tag;
        return fnv1a_hash64(oss.str());
    }

    std::random_device rd;
    unsigned long long seed = (static_cast<unsigned long long>(rd()) << 32)
                            ^ static_cast<unsigned long long>(rd())
                            ^ (static_cast<unsigned long long>(point_index + 1) << 20)
                            ^ (static_cast<unsigned long long>(attempt_serial + 1) << 4)
                            ^ fnv1a_hash64(tag);
    return seed;
}

// ===============================
// 固定简单无向 ER 网络 G(N,M)
// 与原 ER 密度扫描代码一致：随机抽取无重复、无自环边，
// 直到边数达到 M = round(N * <k> / 2)。
// ===============================
std::vector<std::vector<int>> build_er_neighbors(
    int node_count,
    double mean_degree,
    std::mt19937_64& rng
) {
    if (node_count <= 0) {
        throw std::runtime_error("Node count must be positive.");
    }
    if (mean_degree < 0.0 || mean_degree >= static_cast<double>(node_count)) {
        throw std::runtime_error("ER_MEAN_DEGREE must satisfy 0 <= k < N.");
    }

    const long long target_edges = static_cast<long long>(
        std::llround(static_cast<double>(node_count) * mean_degree / 2.0)
    );

    std::vector<std::vector<int>> neighbors(node_count);
    std::set<std::pair<int, int>> edges;
    std::uniform_int_distribution<int> rand_node(0, node_count - 1);

    while (static_cast<long long>(edges.size()) < target_edges) {
        int u = rand_node(rng);
        int v = rand_node(rng);
        if (u == v) continue;
        if (u > v) std::swap(u, v);

        if (edges.insert({u, v}).second) {
            neighbors[u].push_back(v);
            neighbors[v].push_back(u);
        }
    }

    return neighbors;
}

double compute_average_degree(const std::vector<std::vector<int>>& neighbors) {
    if (neighbors.empty()) return 0.0;
    long long degree_sum = 0;
    for (const auto& nbs : neighbors) {
        degree_sum += static_cast<long long>(nbs.size());
    }
    return static_cast<double>(degree_sum) / static_cast<double>(neighbors.size());
}

std::pair<int, int> compute_min_max_degree(
    const std::vector<std::vector<int>>& neighbors
) {
    if (neighbors.empty()) return {0, 0};

    int min_degree = static_cast<int>(neighbors.front().size());
    int max_degree = min_degree;
    for (const auto& nbs : neighbors) {
        int degree = static_cast<int>(nbs.size());
        min_degree = std::min(min_degree, degree);
        max_degree = std::max(max_degree, degree);
    }
    return {min_degree, max_degree};
}

// ===============================
// 包含中心节点的三阶拓扑邻域
// 不舍弃任何节点；每个节点按自身实际邻域大小归一化。
// ===============================
std::vector<std::vector<int>> build_radius_neighborhoods(
    const std::vector<std::vector<int>>& neighbors,
    int radius
) {
    if (radius < 0) throw std::runtime_error("LOCAL_RADIUS must be non-negative.");

    const int node_count = static_cast<int>(neighbors.size());
    std::vector<std::vector<int>> neighborhoods(node_count);
    std::vector<int> visited_stamp(node_count, 0);
    std::vector<int> queue_nodes(node_count, 0);
    std::vector<int> queue_depth(node_count, 0);
    int stamp = 0;

    for (int start = 0; start < node_count; ++start) {
        if (stamp == INT_MAX) {
            std::fill(visited_stamp.begin(), visited_stamp.end(), 0);
            stamp = 1;
        } else {
            ++stamp;
        }

        int head = 0;
        int tail = 0;
        visited_stamp[start] = stamp;
        queue_nodes[tail] = start;
        queue_depth[tail] = 0;
        ++tail;

        auto& local = neighborhoods[start];
        local.clear();

        while (head < tail) {
            const int u = queue_nodes[head];
            const int depth = queue_depth[head];
            ++head;
            local.push_back(u);

            if (depth >= radius) continue;
            for (int nb : neighbors[u]) {
                if (visited_stamp[nb] == stamp) continue;
                visited_stamp[nb] = stamp;
                queue_nodes[tail] = nb;
                queue_depth[tail] = depth + 1;
                ++tail;
            }
        }
    }
    return neighborhoods;
}

struct NeighborhoodSizeSummary {
    int min_size = 0;
    int max_size = 0;
    double mean_size = 0.0;
    int count_lt20 = 0;
    int count_lt30 = 0;
    int count_lt40 = 0;
};

NeighborhoodSizeSummary summarize_neighborhood_sizes(
    const std::vector<std::vector<int>>& neighborhoods
) {
    NeighborhoodSizeSummary out;
    if (neighborhoods.empty()) return out;

    out.min_size = static_cast<int>(neighborhoods.front().size());
    out.max_size = out.min_size;
    long long total = 0;
    for (const auto& local : neighborhoods) {
        const int size = static_cast<int>(local.size());
        out.min_size = std::min(out.min_size, size);
        out.max_size = std::max(out.max_size, size);
        total += size;
        if (size < 20) ++out.count_lt20;
        if (size < 30) ++out.count_lt30;
        if (size < 40) ++out.count_lt40;
    }
    out.mean_size = static_cast<double>(total) / neighborhoods.size();
    return out;
}

// ===============================
// group / branch 设置
// ===============================
enum class InitialConditionMode { ALL_AB, RANDOM_AB_FRACTION };
enum class RAssignmentMode { SHARED_R, INDEPENDENT_R, ANTI_CORRELATED_R };

struct InitialConditionConfig {
    InitialConditionMode mode = InitialConditionMode::ALL_AB;
    double ab_fraction = 1.0;
};

struct RAssignmentConfig {
    RAssignmentMode mode = RAssignmentMode::SHARED_R;
};

InitialConditionConfig init_cfg_for_branch(const std::string& branch) {
    if (branch == "extinction") {
        return {InitialConditionMode::ALL_AB, 1.0};
    }
    return {InitialConditionMode::RANDOM_AB_FRACTION, 0.002};
}

RAssignmentConfig r_assignment_for_group(const std::string& group) {
    if (group == "uniform_independent") return {RAssignmentMode::INDEPENDENT_R};
    if (group == "uniform_negative") return {RAssignmentMode::ANTI_CORRELATED_R};
    return {RAssignmentMode::SHARED_R};
}

fs::path R_input_dir_for_group(const std::string& group) {
    return (group == "sigma0_shared") ? sigma0_input_dir : uniform_input_dir;
}

std::vector<std::string> experiment_groups() {
    return {"uniform_shared", "uniform_independent", "uniform_negative", "sigma0_shared"};
}

std::vector<std::string> selected_branches() {
    const char* raw = std::getenv("SIS_BRANCH_MODE");
    if (!raw) return {"outbreak", "extinction"};

    std::string mode = to_lower_copy(trim(raw));
    if (mode == "outbreak") return {"outbreak"};
    if (mode == "extinction") return {"extinction"};
    return {"outbreak", "extinction"};
}

// ===============================
// avg_all_mu.csv 读取
// 优先 avg_rho_AB，若无则使用 avg_rho_total
// ===============================
struct AvgAllRecord {
    double mu = 0.0;
    double metric_value = 0.0;
};

struct AvgRecordsWithMetric {
    std::vector<AvgAllRecord> records;
    std::string metric_name;
};

AvgRecordsWithMetric read_avg_all_mu_records_sorted(const fs::path& avg_all_mu_path) {
    AvgRecordsWithMetric out;
    if (!fs::exists(avg_all_mu_path)) return out;

    std::ifstream fin(avg_all_mu_path);
    if (!fin.is_open()) return out;

    std::string header_line;
    if (!std::getline(fin, header_line)) return out;
    auto header = split_csv_simple(trim(header_line));

    int mu_col = find_column_index(header, "mu");
    int rho_ab_col = find_column_index(header, "avg_rho_AB");
    int rho_total_col = find_column_index(header, "avg_rho_total");
    int metric_col = -1;

    if (rho_ab_col >= 0) {
        metric_col = rho_ab_col;
        out.metric_name = "avg_rho_AB";
    } else if (rho_total_col >= 0) {
        metric_col = rho_total_col;
        out.metric_name = "avg_rho_total";
    }

    if (mu_col < 0 || metric_col < 0) return out;

    std::string line;
    while (std::getline(fin, line)) {
        line = trim(line);
        if (line.empty()) continue;
        auto parts = split_csv_simple(line);
        if (static_cast<int>(parts.size()) <= std::max(mu_col, metric_col)) continue;

        try {
            AvgAllRecord rec;
            rec.mu = std::stod(parts[mu_col]);
            rec.metric_value = std::stod(parts[metric_col]);
            if (std::isfinite(rec.mu)) out.records.push_back(rec);
        } catch (...) {
            continue;
        }
    }

    std::sort(out.records.begin(), out.records.end(), [](const auto& a, const auto& b) {
        return a.mu < b.mu;
    });
    return out;
}

std::vector<AvgAllRecord> unique_records_in_scan_range(const AvgRecordsWithMetric& data) {
    std::map<long long, AvgAllRecord> unique_by_mu;
    for (const auto& rec : data.records) {
        if (!is_mu_in_scan_range(rec.mu)) continue;
        long long key = static_cast<long long>(std::llround(rec.mu * 1000000.0));
        AvgAllRecord clean;
        clean.mu = static_cast<double>(key) / 1000000.0;
        clean.metric_value = rec.metric_value;
        unique_by_mu[key] = clean;
    }

    std::vector<AvgAllRecord> out;
    out.reserve(unique_by_mu.size());
    for (const auto& kv : unique_by_mu) out.push_back(kv.second);
    return out;
}

bool find_first_positive_mu(const AvgRecordsWithMetric& data, double& threshold_mu) {
    for (const auto& rec : data.records) {
        if (std::isfinite(rec.metric_value) && rec.metric_value > POSITIVE_DENSITY_EPS) {
            threshold_mu = rec.mu;
            return true;
        }
    }
    threshold_mu = std::numeric_limits<double>::quiet_NaN();
    return false;
}

// ===============================
// R 文件读取、查找与自动生成
// ===============================
bool extract_mu_from_filename(const std::string& filename, double& mu) {
    static const std::regex pattern(R"(mu_?([0-9]+(?:[\.p][0-9]+)?))");
    std::smatch match;
    if (!std::regex_search(filename, match, pattern)) return false;

    std::string token = match[1].str();
    std::replace(token.begin(), token.end(), 'p', '.');
    mu = std::stod(token);
    return true;
}

bool find_R_file_for_exact_mu(const fs::path& input_dir, double target_mu, fs::path& out_path) {
    if (!fs::exists(input_dir)) return false;

    for (const auto& entry : fs::directory_iterator(input_dir)) {
        if (!entry.is_regular_file()) continue;
        if (entry.path().extension() != ".csv") continue;

        double file_mu = 0.0;
        if (!extract_mu_from_filename(entry.path().filename().string(), file_mu)) continue;
        if (std::abs(file_mu - target_mu) < 5e-7) {
            out_path = entry.path();
            return true;
        }
    }
    return false;
}

void save_R_values_precise(const fs::path& filepath, const std::vector<double>& values) {
    fs::create_directories(filepath.parent_path());
    std::ofstream fout(filepath);
    if (!fout.is_open()) {
        throw std::runtime_error("Cannot write R file: " + filepath.string());
    }
    fout << std::fixed << std::setprecision(12);
    for (double v : values) fout << v << "\n";
}

std::vector<double> generate_uniform_base_exact_mean(std::size_t n, unsigned long long seed) {
    std::vector<double> values;
    values.reserve(n);

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(0.0, AUTO_UNIFORM_HALF_WIDTH);

    std::size_t pair_count = n / 2;
    for (std::size_t i = 0; i < pair_count; ++i) {
        double d = dist(rng);
        values.push_back(AUTO_UNIFORM_BASE_MU - d);
        values.push_back(AUTO_UNIFORM_BASE_MU + d);
    }
    if (n % 2 == 1) values.push_back(AUTO_UNIFORM_BASE_MU);
    return values;
}

fs::path generate_R_file_for_group_mu(const std::string& group, double mu) {
    if (group == "sigma0_shared") {
        std::vector<double> values(N, mu);
        fs::path path = sigma0_input_dir /
            ("mu_" + format_mu(mu)
             + "_range_" + format_mu(mu)
             + "_" + format_mu(mu) + ".csv");
        save_R_values_precise(path, values);
        return path;
    }

    if (group == "uniform_shared"
        || group == "uniform_independent"
        || group == "uniform_negative") {

        static std::vector<double> base = generate_uniform_base_exact_mean(
            static_cast<std::size_t>(N), AUTO_UNIFORM_BASE_SEED
        );

        std::vector<double> values = base;
        double shift = mu - AUTO_UNIFORM_BASE_MU;
        for (double& v : values) v += shift;
        std::sort(values.begin(), values.end());

        double lower = mu - AUTO_UNIFORM_HALF_WIDTH;
        double upper = mu + AUTO_UNIFORM_HALF_WIDTH;
        fs::path path = uniform_input_dir /
            ("mu_" + format_mu(mu)
             + "_range_" + format_mu(lower)
             + "_" + format_mu(upper)
             + "_uniform.csv");
        save_R_values_precise(path, values);
        return path;
    }

    throw std::runtime_error("Unknown group when generating R file: " + group);
}

bool ensure_R_file_for_exact_mu(
    const std::string& group,
    double target_mu,
    fs::path& out_path,
    bool& generated
) {
    generated = false;
    fs::path input_dir = R_input_dir_for_group(group);

    if (find_R_file_for_exact_mu(input_dir, target_mu, out_path)) return true;

    out_path = generate_R_file_for_group_mu(group, target_mu);
    generated = true;
    return fs::exists(out_path);
}

std::vector<double> load_R_values(const fs::path& path) {
    std::vector<double> values;
    std::ifstream fin(path);
    if (!fin.is_open()) {
        throw std::runtime_error("Cannot open R file: " + path.string());
    }

    std::string line;
    while (std::getline(fin, line)) {
        line = trim(line);
        if (line.empty()) continue;
        for (const auto& p : split(line, ',')) {
            if (!trim(p).empty()) values.push_back(std::stod(p));
        }
    }

    if (static_cast<int>(values.size()) != N) {
        std::ostringstream oss;
        oss << "R file length mismatch: " << path.string()
            << ", got " << values.size() << ", expected " << N;
        throw std::runtime_error(oss.str());
    }
    return values;
}

// ===============================
// 状态与传播规则
// 状态编码：0=S, 1=A, 2=B, 3=AB
// ===============================
struct CountsAndDensity {
    int count_S = 0;
    int count_A = 0;
    int count_B = 0;
    int count_AB = 0;

    bool both_diseases_present() const {
        return (count_A + count_AB) > 0 && (count_B + count_AB) > 0;
    }
};

std::string death_reason_from_counts(const CountsAndDensity& d) {
    bool A_present = (d.count_A + d.count_AB) > 0;
    bool B_present = (d.count_B + d.count_AB) > 0;
    if (!A_present && !B_present) return "both_extinct";
    if (!A_present) return "A_extinct";
    if (!B_present) return "B_extinct";
    return "none";
}

CountsAndDensity count_state(const std::vector<unsigned char>& state) {
    CountsAndDensity d;
    for (unsigned char x : state) {
        if (x == 0) ++d.count_S;
        else if (x == 1) ++d.count_A;
        else if (x == 2) ++d.count_B;
        else if (x == 3) ++d.count_AB;
    }
    return d;
}

void initialize_state(
    std::vector<unsigned char>& state,
    const InitialConditionConfig& cfg,
    std::mt19937_64& rng
) {
    if (cfg.mode == InitialConditionMode::ALL_AB) {
        std::fill(state.begin(), state.end(), static_cast<unsigned char>(3));
        return;
    }

    std::fill(state.begin(), state.end(), static_cast<unsigned char>(0));
    int seed_count = std::max(1, static_cast<int>(std::round(N * cfg.ab_fraction)));
    seed_count = std::min(seed_count, N);

    std::vector<int> node_indices(N);
    std::iota(node_indices.begin(), node_indices.end(), 0);
    std::shuffle(node_indices.begin(), node_indices.end(), rng);
    for (int i = 0; i < seed_count; ++i) state[node_indices[i]] = 3;
}

double bounded_edge_probability(double p) {
    return std::clamp(p, 0.0, 1.0);
}

double infection_probability(double edge_prob, int infected_neighbors) {
    if (infected_neighbors <= 0) return 0.0;
    edge_prob = bounded_edge_probability(edge_prob);
    return 1.0 - std::pow(1.0 - edge_prob, infected_neighbors);
}

void assign_R_for_two_diseases(
    const std::vector<double>& R_values,
    const RAssignmentConfig& r_cfg,
    std::mt19937_64& rng,
    std::vector<double>& R_perm_A,
    std::vector<double>& R_perm_B
) {
    R_perm_A = R_values;
    std::shuffle(R_perm_A.begin(), R_perm_A.end(), rng);

    if (r_cfg.mode == RAssignmentMode::SHARED_R) {
        R_perm_B = R_perm_A;
        return;
    }

    if (r_cfg.mode == RAssignmentMode::INDEPENDENT_R) {
        R_perm_B = R_values;
        std::shuffle(R_perm_B.begin(), R_perm_B.end(), rng);
        return;
    }

    std::vector<int> order(N);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int lhs, int rhs) {
        if (R_perm_A[lhs] == R_perm_A[rhs]) return lhs < rhs;
        return R_perm_A[lhs] < R_perm_A[rhs];
    });

    std::vector<double> sorted_R = R_values;
    std::sort(sorted_R.begin(), sorted_R.end());
    R_perm_B.assign(N, 0.0);
    for (int rank = 0; rank < N; ++rank) {
        R_perm_B[order[rank]] = sorted_R[N - 1 - rank];
    }
}

// ===============================
// 三阶局部活跃核心团簇
// 1) 后30000步计算每个节点AB占据率 Xbar_AB_i；
// 2) 对三阶拓扑邻域求局部平均 rho_AB_local；
// 3) rho_AB_local > ETA_AB 时为活跃核心节点；
// 4) 在ER原始边上识别活跃核心节点的连通分量。
// ===============================
struct LocalCoreClusterStats {
    int S_max_core = 0;
    int core_cluster_count = 0;
    int active_core_nodes = 0;
    double active_core_fraction = 0.0;
};

struct ClusterWorkspace {
    std::vector<int> visited_stamp;
    std::vector<int> queue_nodes;
    int stamp = 0;

    ClusterWorkspace()
        : visited_stamp(N, 0), queue_nodes(N, 0) {}

    int next_stamp() {
        if (stamp == INT_MAX) {
            std::fill(visited_stamp.begin(), visited_stamp.end(), 0);
            stamp = 1;
        } else {
            ++stamp;
            if (stamp == 0) stamp = 1;
        }
        return stamp;
    }
};

LocalCoreClusterStats compute_local_core_clusters(
    const std::vector<double>& Xbar_AB_i,
    const std::vector<std::vector<int>>& local_neighborhoods,
    const std::vector<std::vector<int>>& neighbors,
    ClusterWorkspace& workspace
) {
    if (static_cast<int>(Xbar_AB_i.size()) != N
        || static_cast<int>(local_neighborhoods.size()) != N) {
        throw std::runtime_error("Local-core input size mismatch.");
    }

    std::vector<unsigned char> active_core(N, 0);
    LocalCoreClusterStats stats;

    for (int u = 0; u < N; ++u) {
        const auto& local = local_neighborhoods[u];
        double sum = 0.0;
        for (int node : local) sum += Xbar_AB_i[node];
        const double rho_local = local.empty()
            ? 0.0
            : sum / static_cast<double>(local.size());

        if (rho_local > ETA_AB) {
            active_core[u] = 1;
            ++stats.active_core_nodes;
        }
    }

    stats.active_core_fraction = static_cast<double>(stats.active_core_nodes) / N;
    const int current_stamp = workspace.next_stamp();

    for (int start = 0; start < N; ++start) {
        if (!active_core[start]) continue;
        if (workspace.visited_stamp[start] == current_stamp) continue;

        ++stats.core_cluster_count;
        int head = 0;
        int tail = 0;
        int cluster_size = 0;
        workspace.visited_stamp[start] = current_stamp;
        workspace.queue_nodes[tail++] = start;

        while (head < tail) {
            const int u = workspace.queue_nodes[head++];
            ++cluster_size;
            for (int nb : neighbors[u]) {
                if (active_core[nb]
                    && workspace.visited_stamp[nb] != current_stamp) {
                    workspace.visited_stamp[nb] = current_stamp;
                    workspace.queue_nodes[tail++] = nb;
                }
            }
        }
        stats.S_max_core = std::max(stats.S_max_core, cluster_size);
    }

    return stats;
}

// ===============================
// 单次模拟结果
// ===============================
struct AttemptResult {
    bool success = false;
    int stop_time = -1;
    std::string death_reason = "none";
    CountsAndDensity stop_counts;
    double S_max_core = 0.0;
    double core_cluster_count = 0.0;
    double active_core_fraction = 0.0;
    int measured_steps = 0;
};

AttemptResult run_one_attempt(
    const std::vector<double>& R_perm_A,
    const std::vector<double>& R_perm_B,
    double cooperativity_xi,
    const std::vector<std::vector<int>>& neighbors,
    const std::vector<std::vector<int>>& local_neighborhoods,
    const InitialConditionConfig& init_cfg,
    unsigned long long seed
) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uni01(0.0, 1.0);

    std::vector<double> lambdas_A(N);
    std::vector<double> lambdas_B(N);
    for (int i = 0; i < N; ++i) {
        lambdas_A[i] = R_perm_A[i] * RECOVERY_RATE / ER_MEAN_DEGREE;
        lambdas_B[i] = R_perm_B[i] * RECOVERY_RATE / ER_MEAN_DEGREE;
    }

    std::vector<unsigned char> state(N, 0);
    std::vector<unsigned char> new_state(N, 0);
    initialize_state(state, init_cfg, rng);

    CountsAndDensity initial_counts = count_state(state);
    if (!initial_counts.both_diseases_present()) {
        AttemptResult result;
        result.success = false;
        result.stop_time = 0;
        result.death_reason = death_reason_from_counts(initial_counts);
        result.stop_counts = initial_counts;
        return result;
    }

    std::vector<int> AB_count_i(N, 0);
    int measured_steps = 0;

    for (int t = 1; t <= T_MAX; ++t) {
        CountsAndDensity next_counts;

        for (int i = 0; i < N; ++i) {
            const unsigned char current = state[i];
            const bool hasA = (current & 1) != 0;
            const bool hasB = (current & 2) != 0;

            int neighbors_with_A = 0;
            int neighbors_with_B = 0;
            for (int nb : neighbors[i]) {
                if ((state[nb] & 1) != 0) ++neighbors_with_A;
                if ((state[nb] & 2) != 0) ++neighbors_with_B;
            }

            bool nextA = hasA;
            bool nextB = hasB;
            if (hasA && uni01(rng) < RECOVERY_RATE) nextA = false;
            if (hasB && uni01(rng) < RECOVERY_RATE) nextB = false;

            if (!hasA && neighbors_with_A > 0) {
                const double edge_prob_A = hasB
                    ? cooperativity_xi * lambdas_A[i]
                    : lambdas_A[i];
                if (uni01(rng) < infection_probability(edge_prob_A, neighbors_with_A)) {
                    nextA = true;
                }
            }

            if (!hasB && neighbors_with_B > 0) {
                const double edge_prob_B = hasA
                    ? cooperativity_xi * lambdas_B[i]
                    : lambdas_B[i];
                if (uni01(rng) < infection_probability(edge_prob_B, neighbors_with_B)) {
                    nextB = true;
                }
            }

            unsigned char updated = 0;
            if (nextA) updated |= 1;
            if (nextB) updated |= 2;
            new_state[i] = updated;

            if (updated == 0) ++next_counts.count_S;
            else if (updated == 1) ++next_counts.count_A;
            else if (updated == 2) ++next_counts.count_B;
            else if (updated == 3) ++next_counts.count_AB;
        }

        state.swap(new_state);

        if (!next_counts.both_diseases_present()) {
            AttemptResult result;
            result.success = false;
            result.stop_time = t;
            result.death_reason = death_reason_from_counts(next_counts);
            result.stop_counts = next_counts;
            result.measured_steps = measured_steps;
            return result;
        }

        if (t > T_RELAX) {
            ++measured_steps;
            for (int i = 0; i < N; ++i) {
                if (state[i] == 3) ++AB_count_i[i];
            }
        }
    }

    std::vector<double> Xbar_AB_i(N, 0.0);
    if (measured_steps > 0) {
        for (int i = 0; i < N; ++i) {
            Xbar_AB_i[i] = static_cast<double>(AB_count_i[i])
                         / static_cast<double>(measured_steps);
        }
    }

    ClusterWorkspace workspace;
    LocalCoreClusterStats stats = compute_local_core_clusters(
        Xbar_AB_i, local_neighborhoods, neighbors, workspace
    );

    AttemptResult result;
    result.success = true;
    result.stop_time = T_MAX;
    result.death_reason = "none";
    result.stop_counts = count_state(state);
    result.S_max_core = static_cast<double>(stats.S_max_core);
    result.core_cluster_count = static_cast<double>(stats.core_cluster_count);
    result.active_core_fraction = stats.active_core_fraction;
    result.measured_steps = measured_steps;
    return result;
}

// ===============================
// 点任务与累计结果
// ===============================
struct PointTask {
    std::string group;
    std::string branch;
    double mu = 0.0;
    double old_metric_value = 0.0;
    std::string old_metric_name;
    bool threshold_found = false;
    double threshold_mu = std::numeric_limits<double>::quiet_NaN();
    int planned_attempts = LOOPS_BEFORE_THRESHOLD;
    fs::path R_file_path;
    bool R_file_generated = false;
    InitialConditionConfig init_cfg;
    RAssignmentConfig r_cfg;
};

struct PointAccumulator {
    int initial_attempts = 0;
    int repair_attempts = 0;
    int successful_attempts = 0;
    int failed_attempts = 0;
    int repair_rounds = 0;
    std::vector<double> successful_S_max_core;
    std::vector<double> successful_core_cluster_count;
    std::vector<double> successful_active_core_fraction;
};

struct MeanStd {
    double mean = std::numeric_limits<double>::quiet_NaN();
    double stddev = std::numeric_limits<double>::quiet_NaN();
};

MeanStd mean_and_population_std(const std::vector<double>& values) {
    MeanStd out;
    if (values.empty()) return out;

    double sum = std::accumulate(values.begin(), values.end(), 0.0);
    out.mean = sum / static_cast<double>(values.size());

    double sq = 0.0;
    for (double v : values) {
        double d = v - out.mean;
        sq += d * d;
    }
    out.stddev = std::sqrt(sq / static_cast<double>(values.size()));
    return out;
}

// ===============================
// 日志
// ===============================
void append_attempt_log(
    const fs::path& log_path,
    const PointTask& task,
    int point_index,
    int attempt_serial,
    const std::string& phase,
    const AttemptResult& result
) {
#ifdef _OPENMP
#pragma omp critical(attempt_log_write)
#endif
    {
        bool new_file = !fs::exists(log_path);
        std::ofstream fout(log_path, std::ios::app);
        if (!fout.is_open()) {
            throw std::runtime_error("Cannot write attempt log: " + log_path.string());
        }

        if (new_file) {
            fout << "time,point_index,group,branch,mu,phase,attempt_serial,status,stop_time,death_reason,count_S,count_A,count_B,count_AB,S_max_core,core_cluster_count,active_core_fraction,measured_steps\n";
        }

        fout << current_time_string()
             << "," << point_index
             << "," << task.group
             << "," << task.branch
             << "," << format_mu(task.mu)
             << "," << phase
             << "," << attempt_serial
             << "," << (result.success ? "success" : "failed")
             << "," << result.stop_time
             << "," << result.death_reason
             << "," << result.stop_counts.count_S
             << "," << result.stop_counts.count_A
             << "," << result.stop_counts.count_B
             << "," << result.stop_counts.count_AB
             << "," << std::fixed << std::setprecision(12) << result.S_max_core
             << "," << result.core_cluster_count
             << "," << result.active_core_fraction
             << "," << result.measured_steps
             << "\n";
    }
}

void append_message_log(
    const fs::path& path,
    const std::string& group,
    const std::string& branch,
    double mu,
    const std::string& event,
    const std::string& detail
) {
#ifdef _OPENMP
#pragma omp critical(message_log_write)
#endif
    {
        bool new_file = !fs::exists(path);
        std::ofstream fout(path, std::ios::app);
        if (!fout.is_open()) {
            throw std::runtime_error("Cannot write message log: " + path.string());
        }
        if (new_file) fout << "time,group,branch,mu,event,detail\n";
        fout << current_time_string()
             << "," << group
             << "," << branch
             << "," << format_mu(mu)
             << "," << event
             << "," << detail
             << "\n";
    }
}

// ===============================
// 任务构建
// ===============================
std::vector<PointTask> build_all_point_tasks(
    const std::vector<std::string>& branches,
    const fs::path& message_log_path
) {
    std::vector<PointTask> tasks;
    const std::string xi_token = "xi_" + token_from_double(TARGET_XI);

    for (const auto& branch : branches) {
        for (const auto& group : experiment_groups()) {
            fs::path avg_path = fs::path(old_result_root_dir)
                              / xi_token
                              / group
                              / branch
                              / "avg_all_mu.csv";

            AvgRecordsWithMetric data = read_avg_all_mu_records_sorted(avg_path);
            if (data.records.empty()) {
                std::cout << "[WARNING] Missing or unreadable avg table: "
                          << avg_path.string() << "\n";
                append_message_log(message_log_path, group, branch,
                                   std::numeric_limits<double>::quiet_NaN(),
                                   "missing_avg_table", avg_path.string());
                continue;
            }

            double threshold_mu = std::numeric_limits<double>::quiet_NaN();
            bool threshold_found = find_first_positive_mu(data, threshold_mu);
            auto selected_records = unique_records_in_scan_range(data);

            std::cout << "[Table] " << group << "/" << branch
                      << ", metric=" << data.metric_name
                      << ", selected_mu=" << selected_records.size();
            if (threshold_found) {
                std::cout << ", first_positive_mu=" << format_mu(threshold_mu) << "\n";
            } else {
                std::cout << ", no positive density -> all selected mu use 20 attempts\n";
            }

            for (const auto& rec : selected_records) {
                fs::path R_path;
                bool generated_R = false;
                if (!ensure_R_file_for_exact_mu(group, rec.mu, R_path, generated_R)) {
                    append_message_log(message_log_path, group, branch, rec.mu,
                                       "skip_mu", "cannot_find_or_generate_R_file");
                    continue;
                }

                PointTask task;
                task.group = group;
                task.branch = branch;
                task.mu = rec.mu;
                task.old_metric_value = rec.metric_value;
                task.old_metric_name = data.metric_name;
                task.threshold_found = threshold_found;
                task.threshold_mu = threshold_mu;
                task.planned_attempts = (threshold_found && rec.mu >= threshold_mu - 1e-10)
                    ? LOOPS_AT_OR_AFTER_THRESHOLD
                    : LOOPS_BEFORE_THRESHOLD;
                task.R_file_path = R_path;
                task.R_file_generated = generated_R;
                task.init_cfg = init_cfg_for_branch(branch);
                task.r_cfg = r_assignment_for_group(group);
                tasks.push_back(task);
            }
        }
    }

    std::sort(tasks.begin(), tasks.end(), [](const PointTask& a, const PointTask& b) {
        if (a.branch != b.branch) return a.branch < b.branch;
        if (a.group != b.group) return a.group < b.group;
        return a.mu < b.mu;
    });
    return tasks;
}

// ===============================
// 一个 mu 点的一批固定尝试
// ===============================
void run_point_batch(
    const PointTask& task,
    PointAccumulator& accumulator,
    int point_index,
    int total_points,
    int batch_attempts,
    const std::string& phase,
    const std::vector<std::vector<int>>& neighbors,
    const std::vector<std::vector<int>>& local_neighborhoods,
    const fs::path& attempt_log_path
) {
    std::vector<double> R_values = load_R_values(task.R_file_path);

    const int starting_serial = accumulator.initial_attempts
                              + accumulator.repair_attempts;

#ifdef _OPENMP
#pragma omp critical(console_write)
#endif
    {
        std::cout << "[Point " << (point_index + 1) << "/" << total_points << "] "
                  << task.group << "/" << task.branch
                  << ", mu=" << format_mu(task.mu)
                  << ", phase=" << phase
                  << ", attempts=" << batch_attempts
                  << " start\n";
    }

    int local_success = 0;
    int local_failed = 0;
    std::vector<double> local_S_max_core;
    std::vector<double> local_core_cluster_count;
    std::vector<double> local_active_core_fraction;
    local_S_max_core.reserve(batch_attempts);
    local_core_cluster_count.reserve(batch_attempts);
    local_active_core_fraction.reserve(batch_attempts);

    for (int k = 1; k <= batch_attempts; ++k) {
        const int attempt_serial = starting_serial + k;

        std::vector<double> R_perm_A;
        std::vector<double> R_perm_B;
        std::mt19937_64 assignment_rng(
            make_seed(point_index, attempt_serial, phase + "_R_assignment")
        );
        assign_R_for_two_diseases(
            R_values, task.r_cfg, assignment_rng, R_perm_A, R_perm_B
        );

        AttemptResult result = run_one_attempt(
            R_perm_A,
            R_perm_B,
            TARGET_XI,
            neighbors,
            local_neighborhoods,
            task.init_cfg,
            make_seed(point_index, attempt_serial, phase + "_dynamics")
        );

        append_attempt_log(
            attempt_log_path, task, point_index, attempt_serial, phase, result
        );

        if (result.success) {
            ++local_success;
            local_S_max_core.push_back(result.S_max_core);
            local_core_cluster_count.push_back(result.core_cluster_count);
            local_active_core_fraction.push_back(result.active_core_fraction);
        } else {
            ++local_failed;
        }
    }

    if (phase == "initial") accumulator.initial_attempts += batch_attempts;
    else accumulator.repair_attempts += batch_attempts;

    accumulator.successful_attempts += local_success;
    accumulator.failed_attempts += local_failed;
    accumulator.successful_S_max_core.insert(
        accumulator.successful_S_max_core.end(),
        local_S_max_core.begin(), local_S_max_core.end()
    );
    accumulator.successful_core_cluster_count.insert(
        accumulator.successful_core_cluster_count.end(),
        local_core_cluster_count.begin(), local_core_cluster_count.end()
    );
    accumulator.successful_active_core_fraction.insert(
        accumulator.successful_active_core_fraction.end(),
        local_active_core_fraction.begin(), local_active_core_fraction.end()
    );

#ifdef _OPENMP
#pragma omp critical(console_write)
#endif
    {
        std::cout << "[Point " << (point_index + 1) << "/" << total_points << "] "
                  << task.group << "/" << task.branch
                  << ", mu=" << format_mu(task.mu)
                  << ", phase=" << phase
                  << ", success=" << local_success
                  << ", failed=" << local_failed
                  << " done\n";
    }
}

// ===============================
// 孤立缺失点检测
// 成功尝试产生的 S_max_core=0 和 core_cluster_count=0 是真实结果，必须保留。
// 只修复：前后 mu 均至少有1次成功，而当前 mu 完全没有成功尝试。
// ===============================
std::vector<int> find_isolated_missing_points(
    const std::vector<PointTask>& tasks,
    const std::vector<PointAccumulator>& accumulators
) {
    std::map<std::string, std::vector<int>> groups;
    for (int i = 0; i < static_cast<int>(tasks.size()); ++i) {
        groups[tasks[i].branch + "|" + tasks[i].group].push_back(i);
    }

    std::set<int> flagged;
    for (auto& kv : groups) {
        auto& indices = kv.second;
        std::sort(indices.begin(), indices.end(), [&](int lhs, int rhs) {
            return tasks[lhs].mu < tasks[rhs].mu;
        });
        if (indices.size() < 3) continue;

        for (size_t j = 1; j + 1 < indices.size(); ++j) {
            const int prev_i = indices[j - 1];
            const int cur_i = indices[j];
            const int next_i = indices[j + 1];

            const bool prev_has_success = accumulators[prev_i].successful_attempts > 0;
            const bool cur_missing = accumulators[cur_i].successful_attempts == 0;
            const bool next_has_success = accumulators[next_i].successful_attempts > 0;
            if (prev_has_success && cur_missing && next_has_success) flagged.insert(cur_i);
        }
    }
    return std::vector<int>(flagged.begin(), flagged.end());
}

// ===============================
// 并行数
// ===============================
int detect_worker_count() {
    const std::vector<std::string> env_names = {
        "SIS_CLUSTER_WORKERS",
        "SIS_CPU_WORKERS",
        "SLURM_CPUS_PER_TASK",
        "SLURM_CPUS_ON_NODE",
        "PBS_NP",
        "NSLOTS",
        "OMP_NUM_THREADS"
    };

    for (const auto& name : env_names) {
        const char* raw = std::getenv(name.c_str());
        if (!raw) continue;
        try {
            int value = std::stoi(std::string(raw));
            if (value > 0) return value;
        } catch (...) {}
    }

    unsigned int hw = std::thread::hardware_concurrency();
    if (hw > 0) return static_cast<int>(hw);

#ifdef _OPENMP
    int omp_threads = omp_get_max_threads();
    if (omp_threads > 0) return omp_threads;
#endif
    return 1;
}

// ===============================
// 输出最终数据
// ===============================
std::string output_file_name(const std::string& group, const std::string& branch) {
    return "xi4_" + group + "_" + branch + "_local_core_radius3_cluster_metrics.csv";
}

void write_final_outputs(
    const fs::path& xi_dir,
    const std::vector<std::string>& branches,
    const std::vector<PointTask>& tasks,
    const std::vector<PointAccumulator>& accumulators,
    const std::set<int>& remaining_missing
) {
    for (const auto& branch : branches) {
        fs::path branch_dir = xi_dir / branch;
        fs::create_directories(branch_dir);

        for (const auto& group : experiment_groups()) {
            std::vector<int> indices;
            for (int i = 0; i < static_cast<int>(tasks.size()); ++i) {
                if (tasks[i].branch == branch && tasks[i].group == group) {
                    indices.push_back(i);
                }
            }
            if (indices.empty()) continue;

            std::sort(indices.begin(), indices.end(), [&](int lhs, int rhs) {
                return tasks[lhs].mu < tasks[rhs].mu;
            });

            fs::path out_path = branch_dir / output_file_name(group, branch);
            std::ofstream fout(out_path);
            if (!fout.is_open()) {
                throw std::runtime_error("Cannot write final output: " + out_path.string());
            }

            fout << "mu,old_metric_name,old_metric_value,threshold_found,threshold_mu,planned_initial_attempts,initial_attempts,repair_attempts,total_attempts,successful_attempts,failed_attempts,success_rate,S_max_core_mean_success,S_max_core_std_success,core_cluster_count_mean_success,core_cluster_count_std_success,active_core_fraction_mean_success,active_core_fraction_std_success,local_radius,eta_AB,repair_rounds,isolated_missing_remaining,R_file_generated\n";
            fout << std::fixed << std::setprecision(12);

            for (int idx : indices) {
                const PointTask& task = tasks[idx];
                const PointAccumulator& acc = accumulators[idx];
                MeanStd smax = mean_and_population_std(acc.successful_S_max_core);
                MeanStd count = mean_and_population_std(acc.successful_core_cluster_count);
                MeanStd active_fraction = mean_and_population_std(acc.successful_active_core_fraction);

                int total_attempts = acc.initial_attempts + acc.repair_attempts;
                double success_rate = total_attempts > 0
                    ? static_cast<double>(acc.successful_attempts) / total_attempts
                    : std::numeric_limits<double>::quiet_NaN();

                fout << format_mu(task.mu)
                     << "," << task.old_metric_name
                     << "," << task.old_metric_value
                     << "," << (task.threshold_found ? 1 : 0)
                     << "," << (task.threshold_found ? format_mu(task.threshold_mu) : "NaN")
                     << "," << task.planned_attempts
                     << "," << acc.initial_attempts
                     << "," << acc.repair_attempts
                     << "," << total_attempts
                     << "," << acc.successful_attempts
                     << "," << acc.failed_attempts
                     << "," << success_rate
                     << "," << (std::isfinite(smax.mean) ? format_double_trimmed(smax.mean, 12) : "NaN")
                     << "," << (std::isfinite(smax.stddev) ? format_double_trimmed(smax.stddev, 12) : "NaN")
                     << "," << (std::isfinite(count.mean) ? format_double_trimmed(count.mean, 12) : "NaN")
                     << "," << (std::isfinite(count.stddev) ? format_double_trimmed(count.stddev, 12) : "NaN")
                     << "," << (std::isfinite(active_fraction.mean) ? format_double_trimmed(active_fraction.mean, 12) : "NaN")
                     << "," << (std::isfinite(active_fraction.stddev) ? format_double_trimmed(active_fraction.stddev, 12) : "NaN")
                     << "," << LOCAL_RADIUS
                     << "," << ETA_AB
                     << "," << acc.repair_rounds
                     << "," << (remaining_missing.count(idx) ? 1 : 0)
                     << "," << (task.R_file_generated ? 1 : 0)
                     << "\n";
            }

            std::cout << "[Output] " << out_path.string()
                      << ", rows=" << indices.size() << "\n";
        }
    }
}

void write_local_neighborhood_summary(
    const fs::path& xi_dir,
    const NeighborhoodSizeSummary& summary
) {
    fs::path path = xi_dir / "radius3_neighborhood_summary.csv";
    std::ofstream fout(path);
    if (!fout.is_open()) {
        throw std::runtime_error("Cannot write neighborhood summary: " + path.string());
    }
    fout << "N,local_radius,eta_AB,all_centers_retained,include_center,mean_size,min_size,max_size,count_lt20,count_lt30,count_lt40\n";
    fout << N
         << "," << LOCAL_RADIUS
         << "," << std::fixed << std::setprecision(12) << ETA_AB
         << ",1,1,"
         << summary.mean_size
         << "," << summary.min_size
         << "," << summary.max_size
         << "," << summary.count_lt20
         << "," << summary.count_lt30
         << "," << summary.count_lt40
         << "\n";
}

void write_threshold_summary(
    const fs::path& xi_dir,
    const std::vector<PointTask>& tasks
) {
    fs::path path = xi_dir / "threshold_summary.csv";
    std::ofstream fout(path);
    if (!fout.is_open()) {
        throw std::runtime_error("Cannot write threshold summary: " + path.string());
    }

    fout << "group,branch,old_metric_name,threshold_found,threshold_mu,selected_mu_count\n";

    std::map<std::string, std::vector<int>> grouped;
    for (int i = 0; i < static_cast<int>(tasks.size()); ++i) {
        grouped[tasks[i].group + "|" + tasks[i].branch].push_back(i);
    }

    for (const auto& kv : grouped) {
        const auto& indices = kv.second;
        const PointTask& first = tasks[indices.front()];
        fout << first.group
             << "," << first.branch
             << "," << first.old_metric_name
             << "," << (first.threshold_found ? 1 : 0)
             << "," << (first.threshold_found ? format_mu(first.threshold_mu) : "NaN")
             << "," << indices.size()
             << "\n";
    }
}

int main() {
    configure_console_encoding();

    try {
        std::vector<std::string> branches = selected_branches();
        fs::path xi_dir = fs::path(output_root_dir) / ("xi_" + token_from_double(TARGET_XI));
        fs::create_directories(xi_dir);

        fs::path attempt_log_path = xi_dir / "run_attempt_log.csv";
        fs::path message_log_path = xi_dir / "run_message_log.csv";
        if (fs::exists(attempt_log_path)) fs::remove(attempt_log_path);
        if (fs::exists(message_log_path)) fs::remove(message_log_path);

        std::cout << "SIS-2R ER radius-3 local active-core cluster scan\n";
        std::cout << "xi=" << TARGET_XI << "\n";
        std::mt19937_64 network_rng(ER_NETWORK_SEED);
        std::vector<std::vector<int>> neighbors = build_er_neighbors(
            N, ER_MEAN_DEGREE, network_rng
        );
        const double actual_average_degree = compute_average_degree(neighbors);
        const auto [min_degree, max_degree] = compute_min_max_degree(neighbors);
        std::vector<std::vector<int>> local_neighborhoods = build_radius_neighborhoods(
            neighbors, LOCAL_RADIUS
        );
        const NeighborhoodSizeSummary local_summary = summarize_neighborhood_sizes(
            local_neighborhoods
        );

        std::cout << "Network: fixed simple undirected ER G(N,M), N=" << N
                  << ", target <k>=" << ER_MEAN_DEGREE
                  << ", actual <k>=" << actual_average_degree
                  << ", min degree=" << min_degree
                  << ", max degree=" << max_degree
                  << ", seed=" << ER_NETWORK_SEED << "\n";
        std::cout << "Local definition: radius=" << LOCAL_RADIUS
                  << ", all centers retained, include center node, eta_AB=" << ETA_AB << "\n";
        std::cout << "Radius-3 neighborhood size: mean=" << local_summary.mean_size
                  << ", min=" << local_summary.min_size
                  << ", max=" << local_summary.max_size
                  << ", count<20=" << local_summary.count_lt20
                  << ", count<30=" << local_summary.count_lt30
                  << ", count<40=" << local_summary.count_lt40 << "\n";
        std::cout << "Mu rule: use only old-table mu values in ["
                  << MU_SCAN_MIN << ", " << MU_SCAN_MAX << "]\n";
        std::cout << "Attempt rule: before threshold=" << LOOPS_BEFORE_THRESHOLD
                  << ", at/after threshold=" << LOOPS_AT_OR_AFTER_THRESHOLD << "\n";
        std::cout << "Averaging rule: successful attempts only\n";
        std::cout << "Metrics: S_max_core and core_cluster_count; diagnostic active_core_fraction\n";
        std::cout << "Repair rule: isolated missing-success points only, max rounds="
                  << MAX_REPAIR_ROUNDS << "\n";
        std::cout << "Branches:";
        for (const auto& branch : branches) std::cout << " " << branch;
        std::cout << "\n";

        std::vector<PointTask> tasks = build_all_point_tasks(branches, message_log_path);
        if (tasks.empty()) {
            std::cout << "No runnable mu points. Check old avg tables and R files.\n";
            return 0;
        }

        write_threshold_summary(xi_dir, tasks);
        write_local_neighborhood_summary(xi_dir, local_summary);

        int detected_workers = detect_worker_count();
        int workers = std::max(1, std::min({
            detected_workers,
            AUTO_MAX_PARALLEL_POINTS,
            static_cast<int>(tasks.size())
        }));

#ifndef _OPENMP
        workers = 1;
#endif

        std::cout << "Runnable mu points=" << tasks.size() << "\n";
        std::cout << "Detected/requested workers=" << detected_workers
                  << ", selected parallel mu points=" << workers << "\n";

        std::vector<PointAccumulator> accumulators(tasks.size());

#ifdef _OPENMP
        omp_set_num_threads(workers);
#pragma omp parallel for schedule(dynamic) num_threads(workers)
#endif
        for (int i = 0; i < static_cast<int>(tasks.size()); ++i) {
            run_point_batch(
                tasks[i],
                accumulators[i],
                i,
                static_cast<int>(tasks.size()),
                tasks[i].planned_attempts,
                "initial",
                neighbors,
                local_neighborhoods,
                attempt_log_path
            );
        }

        for (int repair_round = 1; repair_round <= MAX_REPAIR_ROUNDS; ++repair_round) {
            std::vector<int> flagged = find_isolated_missing_points(tasks, accumulators);
            if (flagged.empty()) {
                std::cout << "[Repair] No isolated missing-success points after round "
                          << (repair_round - 1) << ".\n";
                break;
            }

            std::cout << "[Repair] Round " << repair_round
                      << ": isolated missing-success points=" << flagged.size() << "\n";

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(workers)
#endif
            for (int k = 0; k < static_cast<int>(flagged.size()); ++k) {
                int idx = flagged[k];
                accumulators[idx].repair_rounds += 1;
                run_point_batch(
                    tasks[idx],
                    accumulators[idx],
                    idx,
                    static_cast<int>(tasks.size()),
                    tasks[idx].planned_attempts,
                    "repair_" + std::to_string(repair_round),
                    neighbors,
                    local_neighborhoods,
                    attempt_log_path
                );
            }
        }

        std::vector<int> remaining = find_isolated_missing_points(tasks, accumulators);
        std::set<int> remaining_set(remaining.begin(), remaining.end());
        for (int idx : remaining) {
            append_message_log(
                message_log_path,
                tasks[idx].group,
                tasks[idx].branch,
                tasks[idx].mu,
                "isolated_missing_remaining",
                "still missing successful attempts after max repair rounds"
            );
        }

        write_final_outputs(
            xi_dir, branches, tasks, accumulators, remaining_set
        );

        std::cout << "\nAll tasks completed.\n";
        std::cout << "Output root: " << xi_dir.string() << "\n";
        std::cout << "Attempt log: " << attempt_log_path.string() << "\n";
        std::cout << "Message log: " << message_log_path.string() << "\n";
        std::cout << "Remaining isolated missing-success points: " << remaining.size() << "\n";

    } catch (const std::exception& e) {
        std::cerr << "Program error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
