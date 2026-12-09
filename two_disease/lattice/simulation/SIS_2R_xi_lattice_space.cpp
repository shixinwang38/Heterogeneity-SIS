#ifdef _MSC_VER
#pragma execution_character_set("utf-8")
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cctype>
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
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#include <windows.h>
#endif

namespace fs = std::filesystem;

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
// 基本参数：保持与你原来的 SIS_2R_xi_lattice.cpp 一致
// ===============================
const int L = 100;
const int N = L * L;
const double LATTICE_DEGREE = 4.0;
const int T_RELAX = 10000;
const int T_MEASURE = 30000;
const int T_MAX = T_RELAX + T_MEASURE;
const double RECOVERY_RATE = 0.5;
const bool FIX_SIMULATION_SEED = false;
const unsigned long long SIMULATION_SEED = 20240509ULL;

// 原平均结果目录：本程序只读取这里的 avg_all_mu.csv，不覆盖它。
const std::string old_result_root_dir = "sis_double_lattice_k4_mu_output";

// 新空间输出目录：lattice 版本单独输出到 sis_double_lattice_k4_mu_space_output。
const std::string space_output_root_dir = "sis_double_lattice_k4_mu_space_output";

// R 文件输入目录：沿用你原程序生成/使用的目录。
const fs::path sigma0_input_dir = "scan_mu_truncnorm_sigma_0";
const fs::path uniform_input_dir = "uniform";

// 空间状态保存时间步范围。
// 当前设置：保存测量阶段的全部时间步，即 10000,10001,...,40000。
// 如果后续只想保存部分时间步，可以改这两个常量或改 main() 中 save_set 的构造方式。
const int SPACE_SAVE_START = T_RELAX;
const int SPACE_SAVE_END = T_MAX;

// 每个 group-branch 内部失败后会一直重复同一个 mu，直到成功。
// 设置为 0 表示无限重试；如果想限制次数，例如最多 100 次，就改为 100。
const int MAX_ATTEMPTS_PER_TASK = 0;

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

std::vector<std::string> split(const std::string& s, char delim) {
    std::vector<std::string> tokens;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, delim)) {
        item = trim(item);
        if (!item.empty()) tokens.push_back(item);
    }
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

std::string format_mu(double mu) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3) << mu;
    return oss.str();
}

std::string format_sigma(double x) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6) << x;
    std::string s = oss.str();
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
    return s.empty() ? "0" : s;
}

std::string path_token_from_double(double value) {
    std::string token = format_sigma(value);
    std::replace(token.begin(), token.end(), '.', 'p');
    std::replace(token.begin(), token.end(), '-', 'm');
    return token;
}

std::string path_token_from_mu(double mu) {
    std::string token = format_mu(mu);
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

bool starts_with_ignore_case(const std::string& text_value, const std::string& prefix) {
    if (text_value.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        unsigned char c1 = static_cast<unsigned char>(text_value[i]);
        unsigned char c2 = static_cast<unsigned char>(prefix[i]);
        if (std::tolower(c1) != std::tolower(c2)) return false;
    }
    return true;
}

// ===============================
// xi 选择：支持单值、多值、range 4,4,1 这种输入
// ===============================
std::vector<double> choose_cooperativity_xi_values() {
    while (true) {
        std::cout << "Select cooperativity coefficient xi (single value, e.g. 4; multiple values, e.g. 1,4;\n"
                  << "or a range, e.g. range 1,4,1):\n> ";
        std::string line;
        std::getline(std::cin, line);
        line = trim(line);
        if (line.empty()) {
            std::cout << "Empty input. Please try again.\n";
            continue;
        }

        std::vector<double> values;
        bool ok = true;
        try {
            if (starts_with_ignore_case(line, "range") || starts_with_ignore_case(line, "r")) {
                std::string rest = trim(line);
                if (starts_with_ignore_case(rest, "range")) rest = trim(rest.substr(5));
                else rest = trim(rest.substr(1));
                std::replace(rest.begin(), rest.end(), ',', ' ');
                std::replace(rest.begin(), rest.end(), ';', ' ');
                std::stringstream ss(rest);
                double start = 0.0, end = 0.0, step = 0.0;
                if (!(ss >> start >> end >> step)) {
                    throw std::runtime_error("Range format should be: range start_xi,end_xi,step");
                }
                if (start < 0.0 || end < 0.0 || step <= 0.0 || end < start) {
                    throw std::runtime_error("Invalid xi range.");
                }
                const double eps = 1e-10;
                for (double x = start; x <= end + eps; x += step) values.push_back(x);
            } else {
                std::replace(line.begin(), line.end(), ',', ' ');
                std::replace(line.begin(), line.end(), ';', ' ');
                std::stringstream ss(line);
                std::string token;
                while (ss >> token) {
                    size_t pos = 0;
                    double xi = std::stod(token, &pos);
                    if (pos != token.size() || xi < 0.0) throw std::runtime_error("Invalid xi value: " + token);
                    values.push_back(xi);
                }
            }
        } catch (const std::exception& e) {
            std::cout << e.what() << "\n";
            ok = false;
        }

        if (ok && !values.empty()) {
            std::sort(values.begin(), values.end());
            values.erase(std::unique(values.begin(), values.end(), [](double a, double b) {
                return std::abs(a - b) < 1e-12;
            }), values.end());
            std::cout << "Final selected xi values: ";
            for (size_t i = 0; i < values.size(); ++i) {
                if (i > 0) std::cout << ", ";
                std::cout << format_sigma(values[i]);
            }
            std::cout << "\n";
            return values;
        }
    }
}

// ===============================
// 二维周期 lattice 网络
// ===============================
std::vector<std::vector<int>> build_lattice_neighbors(int lattice_size) {
    if (lattice_size <= 0) {
        throw std::runtime_error("Lattice size must be positive.");
    }
    std::vector<std::vector<int>> neighbors(lattice_size * lattice_size);
    for (int i = 0; i < lattice_size; ++i) {
        for (int j = 0; j < lattice_size; ++j) {
            int node = i * lattice_size + j;
            int up = ((i - 1 + lattice_size) % lattice_size) * lattice_size + j;
            int down = ((i + 1) % lattice_size) * lattice_size + j;
            int left = i * lattice_size + (j - 1 + lattice_size) % lattice_size;
            int right = i * lattice_size + (j + 1) % lattice_size;
            neighbors[node] = {up, down, left, right};
        }
    }
    return neighbors;
}

// ===============================
// R 文件读取与查找
// ===============================
bool extract_mu_from_filename(const std::string& filename, double& mu) {
    static const std::regex pattern(R"(mu_(\d+(?:\.\d+)?))");
    std::smatch match;
    if (std::regex_search(filename, match, pattern)) {
        mu = std::stod(match[1].str());
        return true;
    }
    return false;
}

std::vector<std::pair<double, fs::path>> scan_input_R_files(const fs::path& input_dir) {
    std::vector<std::pair<double, fs::path>> out;
    if (!fs::exists(input_dir)) return out;
    for (const auto& entry : fs::directory_iterator(input_dir)) {
        if (!entry.is_regular_file()) continue;
        if (entry.path().extension() != ".csv") continue;
        double mu = 0.0;
        if (extract_mu_from_filename(entry.path().filename().string(), mu)) {
            out.push_back({mu, entry.path()});
        }
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    return out;
}

bool find_R_file_for_mu(const fs::path& input_dir, double target_mu, fs::path& out_path) {
    auto files = scan_input_R_files(input_dir);
    for (const auto& item : files) {
        if (std::abs(item.first - target_mu) < 5e-7) {
            out_path = item.second;
            return true;
        }
    }
    return false;
}

std::vector<double> load_R_values(const fs::path& path) {
    std::vector<double> values;
    std::ifstream fin(path);
    if (!fin.is_open()) throw std::runtime_error("Cannot open R file: " + path.string());

    std::string line;
    while (std::getline(fin, line)) {
        line = trim(line);
        if (line.empty()) continue;
        for (const auto& p : split(line, ',')) values.push_back(std::stod(p));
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
// group / branch 设置
// ===============================
enum class InitialConditionMode { ALL_AB, RANDOM_AB_FRACTION };
enum class RAssignmentMode { SHARED_R, INDEPENDENT_R, ANTI_CORRELATED_R };

struct InitialConditionConfig {
    InitialConditionMode mode = InitialConditionMode::ALL_AB;
    double ab_fraction = 1.0;
    std::string label = "init_all_ab";
    std::string description = "all nodes are initially AB";
};

InitialConditionConfig make_all_ab_initial_condition() {
    return {InitialConditionMode::ALL_AB, 1.0, "init_all_ab", "all nodes are initially AB"};
}

InitialConditionConfig make_random_ab_fraction_initial_condition() {
    return {InitialConditionMode::RANDOM_AB_FRACTION, 0.002, "init_ab_0p2percent", "random 0.2% nodes are initially AB"};
}

std::string branch_label_for_output(const InitialConditionConfig& cfg) {
    return cfg.mode == InitialConditionMode::ALL_AB ? "extinction" : "outbreak";
}

struct RAssignmentConfig {
    RAssignmentMode mode = RAssignmentMode::SHARED_R;
    std::string label = "shared_R";
    std::string description = "shared R assignment";
};

RAssignmentConfig make_shared_r_assignment() {
    return {RAssignmentMode::SHARED_R, "shared_R", "disease A and disease B use the same R assignment"};
}

RAssignmentConfig make_independent_r_assignment() {
    return {RAssignmentMode::INDEPENDENT_R, "independent_R", "disease A and disease B use independently shuffled R assignments"};
}

RAssignmentConfig make_anti_correlated_r_assignment() {
    return {RAssignmentMode::ANTI_CORRELATED_R, "anti_correlated_R", "disease A and disease B use reverse-ranked R assignments"};
}

RAssignmentConfig r_assignment_for_group(const std::string& group) {
    if (group == "uniform_independent") return make_independent_r_assignment();
    if (group == "uniform_negative") return make_anti_correlated_r_assignment();
    return make_shared_r_assignment();
}

fs::path R_input_dir_for_group(const std::string& group) {
    if (group == "sigma0_shared") return sigma0_input_dir;
    return uniform_input_dir;
}

// ===============================
// 原 avg_all_mu.csv 扫描：找第一个 avg_rho_total > 0 的 mu
// ===============================
struct AvgAllRecord {
    double mu = 0.0;
    double avg_rho_total = 0.0;
    std::string line;
};

std::vector<AvgAllRecord> read_avg_all_mu_records_sorted(const fs::path& avg_all_mu_path) {
    std::vector<AvgAllRecord> records;
    if (!fs::exists(avg_all_mu_path)) return records;

    std::ifstream fin(avg_all_mu_path);
    if (!fin.is_open()) return records;

    std::string header_line;
    if (!std::getline(fin, header_line)) return records;
    auto header = split_csv_simple(trim(header_line));
    int mu_col = find_column_index(header, "mu");
    int rho_col = find_column_index(header, "avg_rho_total");
    if (mu_col < 0 || rho_col < 0) return records;

    std::string line;
    while (std::getline(fin, line)) {
        line = trim(line);
        if (line.empty()) continue;
        auto parts = split_csv_simple(line);
        if (static_cast<int>(parts.size()) <= std::max(mu_col, rho_col)) continue;
        try {
            AvgAllRecord rec;
            rec.mu = std::stod(parts[mu_col]);
            rec.avg_rho_total = std::stod(parts[rho_col]);
            rec.line = line;
            records.push_back(rec);
        } catch (...) {
            continue;
        }
    }

    std::sort(records.begin(), records.end(), [](const auto& a, const auto& b) { return a.mu < b.mu; });
    return records;
}

bool find_first_nonzero_mu(const fs::path& avg_all_mu_path, double& out_mu, double& out_rho) {
    auto records = read_avg_all_mu_records_sorted(avg_all_mu_path);
    for (const auto& rec : records) {
        if (std::isfinite(rec.avg_rho_total) && rec.avg_rho_total > 0.0) {
            out_mu = rec.mu;
            out_rho = rec.avg_rho_total;
            return true;
        }
    }
    return false;
}

// ===============================
// 状态、密度、传播规则
// 状态编码：0=S, 1=A, 2=B, 3=AB
// ===============================
struct CountsAndDensity {
    int count_S = 0;
    int count_A = 0;      // 只感染 A
    int count_B = 0;      // 只感染 B
    int count_AB = 0;     // 同时感染 AB
    int count_total = 0;  // A-only + B-only + AB
    double rho_total = 0.0;
    double rho_A = 0.0;   // A-only + AB
    double rho_B = 0.0;   // B-only + AB
    double rho_AB = 0.0;

    bool both_diseases_present() const {
        return (count_A + count_AB) > 0 && (count_B + count_AB) > 0;
    }
};

CountsAndDensity count_state(const std::vector<unsigned char>& state) {
    CountsAndDensity d;
    for (unsigned char x : state) {
        if (x == 0) ++d.count_S;
        else if (x == 1) ++d.count_A;
        else if (x == 2) ++d.count_B;
        else if (x == 3) ++d.count_AB;
    }
    d.count_total = d.count_A + d.count_B + d.count_AB;
    d.rho_total = static_cast<double>(d.count_total) / N;
    d.rho_A = static_cast<double>(d.count_A + d.count_AB) / N;
    d.rho_B = static_cast<double>(d.count_B + d.count_AB) / N;
    d.rho_AB = static_cast<double>(d.count_AB) / N;
    return d;
}

void initialize_state(std::vector<unsigned char>& state, const InitialConditionConfig& cfg, std::mt19937_64& rng) {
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
    } else if (r_cfg.mode == RAssignmentMode::INDEPENDENT_R) {
        R_perm_B = R_values;
        std::shuffle(R_perm_B.begin(), R_perm_B.end(), rng);
    } else {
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
}

void write_density_row(std::ofstream& fout, int time_step, const CountsAndDensity& d) {
    fout << time_step
         << "," << std::fixed << std::setprecision(10) << d.rho_total
         << "," << d.rho_A
         << "," << d.rho_B
         << "," << d.rho_AB
         << "," << d.count_S
         << "," << d.count_A
         << "," << d.count_B
         << "," << d.count_AB << "\n";
}

void write_spatial_snapshot(
    std::ofstream& fout,
    int time_step,
    const std::vector<unsigned char>& state,
    const std::vector<double>& R_perm_A,
    const std::vector<double>& R_perm_B
) {
    fout << std::fixed << std::setprecision(12);
    for (int i = 0; i < N; ++i) {
        fout << time_step
             << "," << i
             << "," << static_cast<int>(state[i])
             << "," << R_perm_A[i]
             << "," << R_perm_B[i] << "\n";
    }
}

bool is_save_time(int t, const std::set<int>& save_set) {
    return save_set.find(t) != save_set.end();
}

struct AttemptResult {
    bool success = false;
    int stop_time = -1;
    CountsAndDensity stop_density;
    std::string reason;
};

AttemptResult run_one_space_attempt(
    const std::vector<double>& R_perm_A,
    const std::vector<double>& R_perm_B,
    double mu,
    double cooperativity_xi,
    const std::vector<std::vector<int>>& neighbors,
    const InitialConditionConfig& init_cfg,
    unsigned long long seed,
    const fs::path& density_tmp_path,
    const fs::path& spatial_tmp_path,
    const std::set<int>& save_set,
    int final_save_time
) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uni01(0.0, 1.0);

    std::vector<double> lambdas_A(N);
    std::vector<double> lambdas_B(N);
    for (int i = 0; i < N; ++i) {
        lambdas_A[i] = R_perm_A[i] * RECOVERY_RATE / LATTICE_DEGREE;
        lambdas_B[i] = R_perm_B[i] * RECOVERY_RATE / LATTICE_DEGREE;
    }

    std::vector<unsigned char> state(N, 0);
    std::vector<unsigned char> new_state(N, 0);
    initialize_state(state, init_cfg, rng);

    std::ofstream fout_density(density_tmp_path);
    std::ofstream fout_spatial(spatial_tmp_path);
    if (!fout_density.is_open()) {
        throw std::runtime_error("Cannot create tmp density file: " + density_tmp_path.string());
    }
    if (!fout_spatial.is_open()) {
        throw std::runtime_error("Cannot create tmp spatial file: " + spatial_tmp_path.string());
    }

    fout_density << "time,rho_total,rho_A,rho_B,rho_AB,count_S,count_A,count_B,count_AB\n";
    fout_spatial << "time,node,state,Ra,Rb\n";

    CountsAndDensity d0 = count_state(state);
    write_density_row(fout_density, 0, d0);
    if (is_save_time(0, save_set)) {
        write_spatial_snapshot(fout_spatial, 0, state, R_perm_A, R_perm_B);
    }

    if (!d0.both_diseases_present() && final_save_time > 0) {
        return {false, 0, d0, "failed at initial state: at least one disease is absent"};
    }

    for (int t = 1; t <= final_save_time; ++t) {
        std::fill(new_state.begin(), new_state.end(), 0);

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
                double edge_prob_A = hasB ? cooperativity_xi * lambdas_A[i] : lambdas_A[i];
                if (uni01(rng) < infection_probability(edge_prob_A, neighbors_with_A)) nextA = true;
            }
            if (!hasB && neighbors_with_B > 0) {
                double edge_prob_B = hasA ? cooperativity_xi * lambdas_B[i] : lambdas_B[i];
                if (uni01(rng) < infection_probability(edge_prob_B, neighbors_with_B)) nextB = true;
            }

            unsigned char updated = 0;
            if (nextA) updated |= 1;
            if (nextB) updated |= 2;
            new_state[i] = updated;
        }
        state.swap(new_state);

        CountsAndDensity d = count_state(state);
        write_density_row(fout_density, t, d);
        if (is_save_time(t, save_set)) {
            write_spatial_snapshot(fout_spatial, t, state, R_perm_A, R_perm_B);
        }

        // 失败判据：在最后一个保存时间步之前，只要 A 或 B 任一疾病消失，就认为这次 attempt 不完整。
        // 若刚好在最后保存时间步才消失，空间文件已经完整保存，仍视为成功。
        if (t < final_save_time && !d.both_diseases_present()) {
            std::ostringstream oss;
            oss << "failed before final save time: t=" << t
                << ", count_S=" << d.count_S
                << ", count_A=" << d.count_A
                << ", count_B=" << d.count_B
                << ", count_AB=" << d.count_AB;
            return {false, t, d, oss.str()};
        }
    }

    CountsAndDensity dfinal = count_state(state);
    return {true, final_save_time, dfinal, "success: completed all save times"};
}

// ===============================
// 空间任务
// ===============================
struct SpaceTask {
    double xi = 1.0;
    std::string group;
    InitialConditionConfig init_cfg;
    RAssignmentConfig r_cfg;
    std::string branch;
    double selected_mu = 0.0;
    double source_avg_rho_total = 0.0;
    fs::path source_avg_all_mu_path;
    fs::path R_file_path;
    fs::path output_dir;
};

std::vector<SpaceTask> build_space_tasks_for_xi(double xi) {
    const std::vector<std::string> groups = {
        "sigma0_shared",
        "uniform_shared",
        "uniform_independent",
        "uniform_negative"
    };
    const std::vector<InitialConditionConfig> branches = {
        make_all_ab_initial_condition(),
        make_random_ab_fraction_initial_condition()
    };

    std::vector<SpaceTask> tasks;
    std::string xi_token = "xi_" + path_token_from_double(xi);

    for (const auto& group : groups) {
        for (const auto& init_cfg : branches) {
            std::string branch = branch_label_for_output(init_cfg);
            fs::path avg_path = fs::path(old_result_root_dir) / xi_token / group / branch / "avg_all_mu.csv";

            double selected_mu = 0.0;
            double selected_rho = 0.0;
            if (!find_first_nonzero_mu(avg_path, selected_mu, selected_rho)) {
                std::cout << "[Skip] No positive avg_rho_total mu found: " << avg_path.string() << "\n";
                continue;
            }

            fs::path R_file;
            fs::path R_dir = R_input_dir_for_group(group);
            if (!find_R_file_for_mu(R_dir, selected_mu, R_file)) {
                std::cout << "[Skip] Cannot find R file for group=" << group
                          << ", mu=" << format_mu(selected_mu)
                          << " under " << R_dir.string() << "\n";
                continue;
            }

            SpaceTask task;
            task.xi = xi;
            task.group = group;
            task.init_cfg = init_cfg;
            task.r_cfg = r_assignment_for_group(group);
            task.branch = branch;
            task.selected_mu = selected_mu;
            task.source_avg_rho_total = selected_rho;
            task.source_avg_all_mu_path = avg_path;
            task.R_file_path = R_file;
            task.output_dir = fs::path(space_output_root_dir) / xi_token / group / branch;
            tasks.push_back(task);
        }
    }
    return tasks;
}

unsigned long long random_attempt_seed(int task_index, int attempt) {
    if (FIX_SIMULATION_SEED) {
        std::ostringstream oss;
        oss << SIMULATION_SEED << "|task=" << task_index << "|attempt=" << attempt;
        unsigned long long h = 1469598103934665603ULL;
        for (unsigned char c : oss.str()) {
            h ^= static_cast<unsigned long long>(c);
            h *= 1099511628211ULL;
        }
        return h;
    }

    std::random_device rd;
    unsigned long long seed = (static_cast<unsigned long long>(rd()) << 32)
                            ^ static_cast<unsigned long long>(rd())
                            ^ static_cast<unsigned long long>(task_index + 1)
                            ^ (static_cast<unsigned long long>(attempt + 1) << 16);
    return seed;
}

void write_selected_mu_file(const SpaceTask& task, int attempt_count) {
    fs::path path = task.output_dir / "selected_mu.txt";
    std::ofstream fout(path);
    if (!fout.is_open()) throw std::runtime_error("Cannot write selected_mu.txt: " + path.string());
    fout << "xi = " << format_sigma(task.xi) << "\n";
    fout << "group = " << task.group << "\n";
    fout << "branch = " << task.branch << "\n";
    fout << "selected_mu = " << format_mu(task.selected_mu) << "\n";
    fout << "source_avg_rho_total = " << std::fixed << std::setprecision(10) << task.source_avg_rho_total << "\n";
    fout << "attempt_count = " << attempt_count << "\n";
    fout << "status = success\n";
    fout << "source_avg_all_mu = " << task.source_avg_all_mu_path.string() << "\n";
    fout << "R_file = " << task.R_file_path.string() << "\n";
    fout << "density_file = density_timeseries.csv\n";
    fout << "spatial_file = spatial_states.csv\n";
}

void append_log_line(const fs::path& log_path, const std::string& line) {
    std::ofstream fout(log_path, std::ios::app);
    if (!fout.is_open()) throw std::runtime_error("Cannot write log: " + log_path.string());
    fout << line << "\n";
}

void run_one_space_task_until_success(
    const SpaceTask& task,
    int task_index,
    int total_tasks,
    const std::vector<std::vector<int>>& neighbors,
    const std::set<int>& save_set,
    int final_save_time
) {
    fs::create_directories(task.output_dir);
    fs::path log_path = task.output_dir / "run_log.txt";

    {
        std::ofstream fout(log_path);
        if (!fout.is_open()) throw std::runtime_error("Cannot create run_log.txt: " + log_path.string());
        fout << "start_time = " << current_time_string() << "\n";
        fout << "xi = " << format_sigma(task.xi) << "\n";
        fout << "group = " << task.group << "\n";
        fout << "branch = " << task.branch << "\n";
        fout << "selected_mu = " << format_mu(task.selected_mu) << "\n";
        fout << "source_avg_rho_total = " << std::fixed << std::setprecision(10) << task.source_avg_rho_total << "\n";
        fout << "source_avg_all_mu = " << task.source_avg_all_mu_path.string() << "\n";
        fout << "R_file = " << task.R_file_path.string() << "\n";
        fout << "save_time_range = " << SPACE_SAVE_START << "-" << SPACE_SAVE_END << "\n";
        fout << "save_interval = 1\n";
        fout << "save_time_count = " << (SPACE_SAVE_END - SPACE_SAVE_START + 1) << "\n";
        fout << "final_save_time = " << final_save_time << "\n";
        fout << "attempt_rule = retry same mu until a complete trajectory reaches final_save_time\n";
        fout << "R_assignment_rule = fixed once per group-branch-mu task; retry attempts keep the same Ra/Rb\n";
    }

    std::vector<double> R_values = load_R_values(task.R_file_path);

    // 同一个 group-branch-mu 任务只固定生成一次底层 Ra/Rb。
    // 后续失败重跑只改变传播随机过程与初始随机种子，不重新分配 Ra/Rb。
    std::vector<double> fixed_R_perm_A;
    std::vector<double> fixed_R_perm_B;
    std::mt19937_64 r_assignment_rng(random_attempt_seed(task_index, 0));
    assign_R_for_two_diseases(R_values, task.r_cfg, r_assignment_rng, fixed_R_perm_A, fixed_R_perm_B);

    int attempt = 0;
    while (true) {
        ++attempt;
        unsigned long long seed = random_attempt_seed(task_index, attempt);

        fs::path density_tmp = task.output_dir / "density_timeseries.tmp.csv";
        fs::path spatial_tmp = task.output_dir / "spatial_states.tmp.csv";
        fs::path density_final = task.output_dir / "density_timeseries.csv";
        fs::path spatial_final = task.output_dir / "spatial_states.csv";

        try {
            {
#ifdef _OPENMP
#pragma omp critical
#endif
                std::cout << "[Task " << (task_index + 1) << "/" << total_tasks << "] "
                          << "xi=" << format_sigma(task.xi)
                          << ", group=" << task.group
                          << ", branch=" << task.branch
                          << ", mu=" << format_mu(task.selected_mu)
                          << ", attempt=" << attempt << " start\n";
            }

            AttemptResult result = run_one_space_attempt(
                fixed_R_perm_A,
                fixed_R_perm_B,
                task.selected_mu,
                task.xi,
                neighbors,
                task.init_cfg,
                seed,
                density_tmp,
                spatial_tmp,
                save_set,
                final_save_time
            );

            if (result.success) {
                if (fs::exists(density_final)) fs::remove(density_final);
                if (fs::exists(spatial_final)) fs::remove(spatial_final);
                fs::rename(density_tmp, density_final);
                fs::rename(spatial_tmp, spatial_final);
                write_selected_mu_file(task, attempt);

                std::ostringstream oss;
                oss << "attempt " << attempt << ": success, stop_time=" << result.stop_time
                    << ", final_count_S=" << result.stop_density.count_S
                    << ", final_count_A=" << result.stop_density.count_A
                    << ", final_count_B=" << result.stop_density.count_B
                    << ", final_count_AB=" << result.stop_density.count_AB;
                append_log_line(log_path, oss.str());
                append_log_line(log_path, "end_time = " + current_time_string());
                append_log_line(log_path, "final_status = success");

                {
#ifdef _OPENMP
#pragma omp critical
#endif
                    std::cout << "[Task " << (task_index + 1) << "/" << total_tasks << "] "
                              << task.group << "/" << task.branch
                              << " success after " << attempt << " attempt(s). Output: "
                              << task.output_dir.string() << "\n";
                }
                return;
            }

            // 本次失败：删掉 tmp，继续同一个 mu。
            if (fs::exists(density_tmp)) fs::remove(density_tmp);
            if (fs::exists(spatial_tmp)) fs::remove(spatial_tmp);

            std::ostringstream oss;
            oss << "attempt " << attempt << ": failed, " << result.reason;
            append_log_line(log_path, oss.str());

            {
#ifdef _OPENMP
#pragma omp critical
#endif
                std::cout << "[Task " << (task_index + 1) << "/" << total_tasks << "] "
                          << task.group << "/" << task.branch
                          << " attempt " << attempt << " failed; retry same mu. "
                          << result.reason << "\n";
            }
        } catch (const std::exception& e) {
            if (fs::exists(density_tmp)) fs::remove(density_tmp);
            if (fs::exists(spatial_tmp)) fs::remove(spatial_tmp);
            std::ostringstream oss;
            oss << "attempt " << attempt << ": exception, " << e.what();
            append_log_line(log_path, oss.str());

            {
#ifdef _OPENMP
#pragma omp critical
#endif
                std::cerr << "[Task " << (task_index + 1) << "/" << total_tasks << "] exception: "
                          << e.what() << "; retry same mu.\n";
            }
        }

        if (MAX_ATTEMPTS_PER_TASK > 0 && attempt >= MAX_ATTEMPTS_PER_TASK) {
            append_log_line(log_path, "final_status = failed: reached MAX_ATTEMPTS_PER_TASK");
            throw std::runtime_error("Task reached MAX_ATTEMPTS_PER_TASK: " + task.output_dir.string());
        }
    }
}

int detect_worker_count() {
    const std::vector<std::string> env_names = {
        "SIS_SPACE_WORKERS",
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
            int v = std::stoi(std::string(raw));
            if (v > 0) return v;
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

void write_xi_task_summary(double xi, const std::vector<SpaceTask>& tasks) {
    fs::path xi_dir = fs::path(space_output_root_dir) / ("xi_" + path_token_from_double(xi));
    fs::create_directories(xi_dir);
    fs::path summary_path = xi_dir / "space_task_summary.csv";
    std::ofstream fout(summary_path);
    if (!fout.is_open()) throw std::runtime_error("Cannot write summary: " + summary_path.string());
    fout << "xi,group,branch,selected_mu,source_avg_rho_total,source_avg_all_mu,R_file,output_dir\n";
    for (const auto& task : tasks) {
        fout << std::fixed << std::setprecision(6) << task.xi
             << "," << task.group
             << "," << task.branch
             << "," << std::setprecision(3) << task.selected_mu
             << "," << std::setprecision(10) << task.source_avg_rho_total
             << "," << task.source_avg_all_mu_path.string()
             << "," << task.R_file_path.string()
             << "," << task.output_dir.string() << "\n";
    }
}

int main() {
    configure_console_encoding();
    try {
        fs::create_directories(space_output_root_dir);

        if (SPACE_SAVE_START < 0 || SPACE_SAVE_END > T_MAX || SPACE_SAVE_START > SPACE_SAVE_END) {
            throw std::runtime_error("Invalid spatial save range.");
        }

        std::set<int> save_set;
        int final_save_time = SPACE_SAVE_END;
        for (int t = SPACE_SAVE_START; t <= SPACE_SAVE_END; ++t) {
            save_set.insert(t);
        }

        std::cout << "SIS-2R lattice space-output program\n";
        std::cout << "Read old avg tables from: " << fs::absolute(old_result_root_dir).string() << "\n";
        std::cout << "Write new space outputs to: " << fs::absolute(space_output_root_dir).string() << "\n";
        std::cout << "R input dirs: " << sigma0_input_dir.string() << ", " << uniform_input_dir.string() << "\n";
        std::cout << "Space save time range: " << SPACE_SAVE_START << " to " << SPACE_SAVE_END
                  << " (every time step, total " << (SPACE_SAVE_END - SPACE_SAVE_START + 1) << " time points)\n";
        std::cout << "Space file columns: time,node,state,Ra,Rb\n";
        std::cout << "State code: 0=S, 1=A, 2=B, 3=AB\n";
        std::cout << "Retry rule: each task retries the same selected mu until complete.\n";

        std::vector<double> xi_values = choose_cooperativity_xi_values();

        auto neighbors = build_lattice_neighbors(L);
        std::cout << "Network: 2D periodic lattice, L=" << L << ", N=" << N
                  << ", degree=" << LATTICE_DEGREE << "\n";

        for (double xi : xi_values) {
            std::cout << "\n============================================================\n";
            std::cout << "Prepare space tasks for xi = " << format_sigma(xi) << "\n";
            std::cout << "============================================================\n";

            std::vector<SpaceTask> tasks = build_space_tasks_for_xi(xi);
            write_xi_task_summary(xi, tasks);

            if (tasks.empty()) {
                std::cout << "No runnable space tasks for xi=" << format_sigma(xi) << ".\n";
                continue;
            }

            std::cout << "Runnable tasks for xi=" << format_sigma(xi) << ": " << tasks.size() << "\n";
            for (size_t i = 0; i < tasks.size(); ++i) {
                const auto& t = tasks[i];
                std::cout << "  " << (i + 1) << ". " << t.group << "/" << t.branch
                          << ", mu=" << format_mu(t.selected_mu)
                          << ", source avg_rho_total=" << std::setprecision(10) << t.source_avg_rho_total
                          << "\n";
            }

            int detected_workers = detect_worker_count();
            int workers = std::max(1, std::min({8, detected_workers, static_cast<int>(tasks.size())}));
            std::cout << "Parallel rule: run up to 8 group-branch tasks in parallel.\n";
            std::cout << "Detected workers=" << detected_workers << ", selected parallel tasks=" << workers << "\n";

#ifdef _OPENMP
            omp_set_num_threads(workers);
#pragma omp parallel for schedule(dynamic) num_threads(workers)
#endif
            for (int i = 0; i < static_cast<int>(tasks.size()); ++i) {
                run_one_space_task_until_success(
                    tasks[i],
                    i,
                    static_cast<int>(tasks.size()),
                    neighbors,
                    save_set,
                    final_save_time
                );
            }

            std::cout << "All runnable space tasks completed for xi=" << format_sigma(xi) << ".\n";
        }

        std::cout << "\nAll selected xi values completed.\n";
    } catch (const std::exception& e) {
        std::cerr << "Program error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
