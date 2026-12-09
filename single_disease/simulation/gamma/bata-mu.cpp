#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

namespace fs = std::filesystem;

void configure_console_encoding() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
}

// =========================================================
// Basic settings
// =========================================================
const std::size_t N = 10000;

// mean = mu -> Ri range = [mu - 1, mu + 1]
const double HALF_WIDTH = 1.0;

// If true and mu - 1 < 0, lower bound will be forced to 0.
// For the strict translation rule [mu - 1, mu + 1], keep false.
const bool LIMIT_LOWER_TO_ZERO = false;

const unsigned long long BASE_SEED = 123456789ULL;

// Save Ri in ascending order.
const bool SORT_RI_BEFORE_SAVE = true;

// Avoid exact boundary values 0/2, 1/3, etc.
// Values may approach the boundary, e.g. 1.98, but are not forced to equal it.
const double INNER_BOUND_EPS_RATIO = 1e-10;

// Output folder
const std::string OUTPUT_ROOT = "Ri_smooth_skew_sorted_shift_mu_tailrich_output";

// Generate standard mu=1 dataset once, then translate:
// Ri(mu) = Ri(mu=1) + (mu - 1)
const double BASE_MU = 1.0;
const bool TRANSLATE_FROM_BASE_MU = true;

// =========================================================
// Smooth skew profile settings
// =========================================================
// This version uses a bounded truncated-gamma distribution.
// It is smoother than the previous two-block mixture and gives real tails.
// For mu=1, range [0,2], it naturally produces a small number of values
// around 1.95~1.99 without forcing exact 2.0.
//
// left_skew  : peak at smaller Ri, long tail to larger Ri.
// right_skew : peak at larger Ri, long tail to smaller Ri.
//
// gamma_shape controls the peak shape:
//   smaller shape -> stronger skew and heavier tail
//   larger shape  -> weaker skew, closer to symmetric
// gamma_scale is tuned so that the truncated sample mean is close to 1
// before the final exact mean correction.
struct SkewProfile {
    std::string name;
    std::string folder_name;
    double gamma_shape;
    double gamma_scale;
};

const std::vector<SkewProfile> SKEW_PROFILES = {
    // Weak skew: smoother and closer to a normal-like distribution, but still asymmetric.
    {"weak_skew",   "weak_skew",   4.0, 0.2733},

    // Medium skew: recommended main experiment setting.
    {"medium_skew", "medium_skew", 2.5, 0.5124},

    // Strong skew: more obvious peak shift and heavier tail.
    {"strong_skew", "strong_skew", 1.5, 1.4137}
};

// =========================================================
// Utility functions
// =========================================================
std::string trim(const std::string& s) {
    const std::string whitespace = " \t\n\r";
    std::size_t start = s.find_first_not_of(whitespace);
    if (start == std::string::npos) return "";
    std::size_t end = s.find_last_not_of(whitespace);
    return s.substr(start, end - start + 1);
}

std::string format_double(double value, int precision = 6) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << value;
    return oss.str();
}

std::string make_label(double x) {
    std::string s = format_double(x, 6);
    if (s.find('.') != std::string::npos) {
        while (!s.empty() && s.back() == '0') s.pop_back();
        if (!s.empty() && s.back() == '.') s.push_back('0');
    }
    if (s == "-0.0") s = "0.0";
    return s;
}

std::vector<std::string> split_by_comma_or_space(const std::string& s) {
    std::string cleaned = s;
    for (char& c : cleaned) {
        if (c == ',' || c == ';' || c == '\t') c = ' ';
    }
    std::stringstream ss(cleaned);
    std::vector<std::string> tokens;
    std::string token;
    while (ss >> token) tokens.push_back(token);
    return tokens;
}

bool almost_equal(double a, double b, double eps = 1e-12) {
    return std::fabs(a - b) <= eps;
}

double compute_mean(const std::vector<double>& data) {
    if (data.empty()) return 0.0;
    double sum = std::accumulate(data.begin(), data.end(), 0.0);
    return sum / static_cast<double>(data.size());
}

double compute_std(const std::vector<double>& data, double mean) {
    if (data.empty()) return 0.0;
    double accum = 0.0;
    for (double x : data) {
        double d = x - mean;
        accum += d * d;
    }
    return std::sqrt(accum / static_cast<double>(data.size()));
}

double compute_min(const std::vector<double>& data) {
    if (data.empty()) return 0.0;
    return *std::min_element(data.begin(), data.end());
}

double compute_max(const std::vector<double>& data) {
    if (data.empty()) return 0.0;
    return *std::max_element(data.begin(), data.end());
}

void print_stats(const std::string& title, const std::vector<double>& data) {
    double mean = compute_mean(data);
    double stdv = compute_std(data, mean);
    double minv = compute_min(data);
    double maxv = compute_max(data);

    std::cout << "\n" << title << "\n";
    std::cout << "count = " << data.size() << "\n";
    std::cout << std::fixed << std::setprecision(12);
    std::cout << "mean  = " << mean << "\n";
    std::cout << "std   = " << stdv << "\n";
    std::cout << "min   = " << minv << "\n";
    std::cout << "max   = " << maxv << "\n";

    int near_upper_count = 0;
    int near_lower_count = 0;
    const double lower = maxv - 2.0; // Only used for rough printing? Replaced below by percentiles in summary.
    (void)lower;
    for (double x : data) {
        if (x >= maxv - 0.02) near_upper_count++;
        if (x <= minv + 0.02) near_lower_count++;
    }
}

// =========================================================
// File I/O
// =========================================================
void save_csv(const fs::path& filepath, const std::vector<double>& data) {
    std::ofstream ofs(filepath);
    if (!ofs) {
        throw std::runtime_error("Cannot write file: " + filepath.string());
    }

    ofs << std::fixed << std::setprecision(12);
    for (double x : data) {
        ofs << x << '\n';
    }
}

void append_summary(
    std::ofstream& summary,
    const SkewProfile& profile,
    double base_mu,
    double mu,
    double lower,
    double upper,
    const std::string& direction,
    const std::vector<double>& data,
    const fs::path& filepath
) {
    double mean = compute_mean(data);
    double stdv = compute_std(data, mean);
    double minv = compute_min(data);
    double maxv = compute_max(data);

    int count_near_lower = 0;
    int count_near_upper = 0;
    const double width = upper - lower;
    const double near_eps = 0.01 * width; // within 1% of each boundary
    for (double x : data) {
        if (x <= lower + near_eps) count_near_lower++;
        if (x >= upper - near_eps) count_near_upper++;
    }

    summary << std::fixed << std::setprecision(12)
            << direction << ","
            << profile.name << ","
            << profile.gamma_shape << ","
            << profile.gamma_scale << ","
            << base_mu << ","
            << mu << ","
            << (mu - base_mu) << ","
            << lower << ","
            << upper << ","
            << data.size() << ","
            << mean << ","
            << (mean - mu) << ","
            << stdv << ","
            << minv << ","
            << maxv << ","
            << count_near_lower << ","
            << count_near_upper << ","
            << (SORT_RI_BEFORE_SAVE ? "true" : "false") << ","
            << (TRANSLATE_FROM_BASE_MU ? "shifted_from_mu_1" : "direct_generation") << ","
            << filepath.string() << "\n";
}

// =========================================================
// Mean correction
// =========================================================
void force_mean_with_bounds(
    std::vector<double>& data,
    double target_mu,
    double lower,
    double upper
) {
    const int MAX_ITER = 10000;
    const double EPS = 1e-12;
    const std::size_t n = data.size();

    for (int iter = 0; iter < MAX_ITER; ++iter) {
        double current_mean = compute_mean(data);
        double diff = target_mu - current_mean;
        if (std::fabs(diff) < EPS) return;

        double total_need = diff * static_cast<double>(n);
        std::vector<std::size_t> adjustable;
        adjustable.reserve(n);

        if (total_need > 0.0) {
            for (std::size_t i = 0; i < n; ++i) {
                if (data[i] < upper - EPS) adjustable.push_back(i);
            }
        } else {
            for (std::size_t i = 0; i < n; ++i) {
                if (data[i] > lower + EPS) adjustable.push_back(i);
            }
        }

        if (adjustable.empty()) {
            throw std::runtime_error("Cannot force mean because no adjustable values remain.");
        }

        double add_each = total_need / static_cast<double>(adjustable.size());

        for (std::size_t idx : adjustable) {
            data[idx] += add_each;
            if (data[idx] > upper) data[idx] = upper;
            if (data[idx] < lower) data[idx] = lower;
        }
    }

    throw std::runtime_error("Failed to force sample mean within max iterations.");
}

void validate_basic_inputs(double mu, double lower, double upper, std::size_t n) {
    if (n < 2) {
        throw std::runtime_error("N must be at least 2.");
    }
    if (upper <= lower) {
        throw std::runtime_error("upper must be greater than lower.");
    }
    if (mu <= lower || mu >= upper) {
        throw std::runtime_error("mu must be strictly inside [lower, upper].");
    }
}

// =========================================================
// Bounded truncated-gamma generator
// =========================================================
std::vector<double> generate_truncated_gamma_offsets(
    std::size_t n,
    double width,
    const SkewProfile& profile,
    unsigned long long seed
) {
    if (width <= 0.0) {
        throw std::runtime_error("width must be greater than 0.");
    }
    if (profile.gamma_shape <= 0.0 || profile.gamma_scale <= 0.0) {
        throw std::runtime_error("gamma_shape and gamma_scale must be greater than 0.");
    }

    std::mt19937_64 rng(seed);
    std::gamma_distribution<double> gamma_dist(profile.gamma_shape, profile.gamma_scale);

    const double eps = INNER_BOUND_EPS_RATIO * width;
    const double min_offset = eps;
    const double max_offset = width - eps;

    std::vector<double> offsets;
    offsets.reserve(n);

    std::size_t attempts = 0;
    const std::size_t max_attempts = n * 100000ULL;

    while (offsets.size() < n) {
        double y = gamma_dist(rng);
        attempts++;
        if (y > min_offset && y < max_offset) {
            offsets.push_back(y);
        }
        if (attempts > max_attempts) {
            throw std::runtime_error("Too many rejection attempts in truncated gamma generator. Please adjust gamma parameters.");
        }
    }

    return offsets;
}

std::vector<double> generate_smooth_skew_dataset(
    double mu,
    double lower,
    double upper,
    std::size_t n,
    unsigned long long seed,
    const SkewProfile& profile,
    const std::string& direction
) {
    validate_basic_inputs(mu, lower, upper, n);

    const double width = upper - lower;
    const double eps = INNER_BOUND_EPS_RATIO * width;
    const double inner_lower = lower + eps;
    const double inner_upper = upper - eps;

    std::vector<double> offsets = generate_truncated_gamma_offsets(n, width, profile, seed);

    std::vector<double> Ri;
    Ri.reserve(n);

    if (direction == "left_skew") {
        // Peak at smaller Ri, tail to larger Ri.
        for (double y : offsets) {
            Ri.push_back(lower + y);
        }
    } else if (direction == "right_skew") {
        // Mirror distribution: peak at larger Ri, tail to smaller Ri.
        for (double y : offsets) {
            Ri.push_back(upper - y);
        }
    } else {
        throw std::runtime_error("Unknown direction: " + direction);
    }

    // Exact sample mean correction, while avoiding exact boundary values.
    force_mean_with_bounds(Ri, mu, inner_lower, inner_upper);

    if (SORT_RI_BEFORE_SAVE) {
        std::sort(Ri.begin(), Ri.end());
    } else {
        std::mt19937_64 rng(seed + 99991ULL);
        std::shuffle(Ri.begin(), Ri.end(), rng);
    }

    return Ri;
}

std::vector<double> translate_base_dataset_to_mu(
    const std::vector<double>& base_Ri,
    double target_mu,
    double lower,
    double upper
) {
    std::vector<double> Ri;
    Ri.reserve(base_Ri.size());

    const double shift = target_mu - BASE_MU;
    for (double x : base_Ri) {
        Ri.push_back(x + shift);
    }

    const double width = upper - lower;
    const double eps = INNER_BOUND_EPS_RATIO * width;
    const double inner_lower = lower + eps;
    const double inner_upper = upper - eps;

    // Numerical safeguard only. Since base mean is already exactly 1,
    // this should be tiny and should not change the shifted shape.
    force_mean_with_bounds(Ri, target_mu, inner_lower, inner_upper);

    if (SORT_RI_BEFORE_SAVE) {
        std::sort(Ri.begin(), Ri.end());
    }

    return Ri;
}

// =========================================================
// Batch mu input
// =========================================================
std::vector<double> read_mu_list_manual() {
    std::cout << "Input mu values, separated by spaces or commas. Example: 0.5 0.8 1.0 1.2\n";
    std::cout << "mu list: ";

    std::string line;
    std::getline(std::cin, line);
    line = trim(line);

    if (line.empty()) {
        throw std::runtime_error("mu list is empty.");
    }

    std::vector<std::string> tokens = split_by_comma_or_space(line);
    std::vector<double> mu_values;

    for (const std::string& token : tokens) {
        mu_values.push_back(std::stod(token));
    }

    std::sort(mu_values.begin(), mu_values.end());
    mu_values.erase(std::unique(mu_values.begin(), mu_values.end(), [](double a, double b) {
        return almost_equal(a, b, 1e-12);
    }), mu_values.end());

    return mu_values;
}

std::vector<double> read_mu_list_range() {
    std::string start_s, end_s, step_s;
    std::cout << "Input mu_start: ";
    std::getline(std::cin, start_s);
    std::cout << "Input mu_end: ";
    std::getline(std::cin, end_s);
    std::cout << "Input mu_step: ";
    std::getline(std::cin, step_s);

    double start = std::stod(trim(start_s));
    double end = std::stod(trim(end_s));
    double step = std::stod(trim(step_s));

    if (step <= 0.0) {
        throw std::runtime_error("mu_step must be greater than 0.");
    }
    if (end < start) {
        throw std::runtime_error("mu_end must be greater than or equal to mu_start.");
    }

    std::vector<double> mu_values;
    const int MAX_COUNT = 100000;
    int count = 0;

    for (double mu = start; mu <= end + step * 1e-9; mu += step) {
        double rounded = std::round(mu * 1000000000.0) / 1000000000.0;
        mu_values.push_back(rounded);
        ++count;
        if (count > MAX_COUNT) {
            throw std::runtime_error("Too many mu values. Please increase step or reduce range.");
        }
    }

    return mu_values;
}

std::vector<double> read_mu_values() {
    std::cout << "Choose mu input mode:\n";
    std::cout << "1 = manual list, for example: 0.5 0.8 1.0 1.2\n";
    std::cout << "2 = range, for example: start=0.5, end=2.0, step=0.1\n";
    std::cout << "Your choice: ";

    std::string choice_s;
    std::getline(std::cin, choice_s);
    int choice = std::stoi(trim(choice_s));

    if (choice == 1) return read_mu_list_manual();
    if (choice == 2) return read_mu_list_range();

    throw std::runtime_error("Invalid mu input mode. Please choose 1 or 2.");
}

int read_generation_mode() {
    std::cout << "\nChoose distribution direction:\n";
    std::cout << "1 = left_skew only  : peak at smaller Ri, long tail to larger Ri\n";
    std::cout << "2 = right_skew only : peak at larger Ri, long tail to smaller Ri\n";
    std::cout << "3 = both directions\n";
    std::cout << "Your choice: ";

    std::string choice_s;
    std::getline(std::cin, choice_s);
    int choice = std::stoi(trim(choice_s));

    if (choice < 1 || choice > 3) {
        throw std::runtime_error("Invalid distribution direction. Please choose 1, 2, or 3.");
    }
    return choice;
}

std::vector<SkewProfile> read_skew_profiles() {
    std::cout << "\nChoose skew strength profile:\n";
    std::cout << "1 = weak_skew only\n";
    std::cout << "2 = medium_skew only, recommended main experiment\n";
    std::cout << "3 = strong_skew only\n";
    std::cout << "4 = all three profiles\n";
    std::cout << "Your choice: ";

    std::string choice_s;
    std::getline(std::cin, choice_s);
    int choice = std::stoi(trim(choice_s));

    if (choice >= 1 && choice <= 3) {
        return {SKEW_PROFILES[static_cast<std::size_t>(choice - 1)]};
    }
    if (choice == 4) {
        return SKEW_PROFILES;
    }

    throw std::runtime_error("Invalid skew profile choice. Please choose 1, 2, 3, or 4.");
}

unsigned long long make_seed(double mu, const std::string& profile_name, const std::string& direction) {
    long long mu_key = static_cast<long long>(std::llround((mu + 1000.0) * 1000000.0));

    unsigned long long key = 1469598103934665603ULL;
    std::string s = profile_name + "_" + direction;
    for (char c : s) {
        key ^= static_cast<unsigned long long>(static_cast<unsigned char>(c));
        key *= 1099511628211ULL;
    }

    return BASE_SEED + static_cast<unsigned long long>(mu_key) + key;
}

std::string make_filename(double mu, double lower, double upper, const std::string& direction) {
    std::ostringstream filename;
    filename << "mu_" << make_label(mu)
             << "_range_" << make_label(lower)
             << "_" << make_label(upper)
             << "_" << direction << ".csv";
    return filename.str();
}

int main() {
    configure_console_encoding();

    try {
        std::cout << std::fixed << std::setprecision(12);
        std::cout << "Current settings:\n";
        std::cout << "N = " << N << "\n";
        std::cout << "Auto range rule: Ri range = [mu - " << HALF_WIDTH
                  << ", mu + " << HALF_WIDTH << "]\n";
        std::cout << "LIMIT_LOWER_TO_ZERO = " << (LIMIT_LOWER_TO_ZERO ? "true" : "false") << "\n";
        std::cout << "SORT_RI_BEFORE_SAVE = " << (SORT_RI_BEFORE_SAVE ? "true" : "false") << "\n";
        std::cout << "Distribution generator = bounded truncated-gamma, smooth single-peak skew with richer tails\n";
        std::cout << "Mu generation rule = first generate standard dataset at mu = " << BASE_MU
                  << ", then translate to every target mu by adding (mu - " << BASE_MU << ")\n";
        std::cout << "Available skew strength profiles:\n";
        for (std::size_t i = 0; i < SKEW_PROFILES.size(); ++i) {
            const auto& p = SKEW_PROFILES[i];
            std::cout << "  " << (i + 1) << ". " << p.name
                      << " | gamma_shape=" << p.gamma_shape
                      << " | gamma_scale=" << p.gamma_scale
                      << "\n";
        }
        std::cout << "\n";

        std::vector<double> mu_values = read_mu_values();
        int generation_mode = read_generation_mode();
        std::vector<SkewProfile> selected_profiles = read_skew_profiles();

        if (mu_values.empty()) {
            throw std::runtime_error("No mu values were given.");
        }

        std::cout << "\nRun plan:\n";
        std::cout << "mu count = " << mu_values.size() << "\n";
        std::cout << "mu values = ";
        for (std::size_t i = 0; i < mu_values.size(); ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << mu_values[i];
        }
        std::cout << "\n";

        if (generation_mode == 1) std::cout << "direction = left_skew only\n";
        if (generation_mode == 2) std::cout << "direction = right_skew only\n";
        if (generation_mode == 3) std::cout << "direction = both\n";

        std::cout << "skew profiles = ";
        for (std::size_t i = 0; i < selected_profiles.size(); ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << selected_profiles[i].name;
        }
        std::cout << "\n";

        fs::path outdir = fs::path(OUTPUT_ROOT);
        fs::create_directories(outdir);

        fs::path summary_path = outdir / "summary.csv";
        std::ofstream summary(summary_path);
        if (!summary) {
            throw std::runtime_error("Cannot write summary file: " + summary_path.string());
        }
        summary << "direction,profile,gamma_shape,gamma_scale,base_mu,mu,shift,R_min,R_max,count,"
                << "sample_mean,mean_error,sample_std,sample_min,sample_max,count_near_lower_1pct,count_near_upper_1pct,"
                << "sorted,generation_rule,file\n";

        int success_count = 0;
        int fail_count = 0;

        if (generation_mode == 1 || generation_mode == 3) {
            for (const auto& profile : selected_profiles) {
                fs::create_directories(outdir / "left_skew" / profile.folder_name);
            }
        }
        if (generation_mode == 2 || generation_mode == 3) {
            for (const auto& profile : selected_profiles) {
                fs::create_directories(outdir / "right_skew" / profile.folder_name);
            }
        }

        for (const auto& profile : selected_profiles) {
            std::vector<double> base_left;
            std::vector<double> base_right;

            const double base_lower = BASE_MU - HALF_WIDTH;
            const double base_upper = BASE_MU + HALF_WIDTH;

            try {
                if (generation_mode == 1 || generation_mode == 3) {
                    const std::string direction = "left_skew";
                    base_left = generate_smooth_skew_dataset(
                        BASE_MU,
                        base_lower,
                        base_upper,
                        N,
                        make_seed(BASE_MU, profile.name, direction),
                        profile,
                        direction
                    );
                    std::cout << "\nBase dataset generated: " << profile.name << " / " << direction
                              << " at mu = " << BASE_MU
                              << ", base mean = " << compute_mean(base_left)
                              << ", base max = " << compute_max(base_left) << "\n";
                }

                if (generation_mode == 2 || generation_mode == 3) {
                    const std::string direction = "right_skew";
                    base_right = generate_smooth_skew_dataset(
                        BASE_MU,
                        base_lower,
                        base_upper,
                        N,
                        make_seed(BASE_MU, profile.name, direction),
                        profile,
                        direction
                    );
                    std::cout << "\nBase dataset generated: " << profile.name << " / " << direction
                              << " at mu = " << BASE_MU
                              << ", base mean = " << compute_mean(base_right)
                              << ", base max = " << compute_max(base_right) << "\n";
                }
            } catch (const std::exception& e) {
                ++fail_count;
                std::cerr << "Base generation failed for profile = " << profile.name
                          << ": " << e.what() << "\n";
                std::cerr << "Skip this profile.\n";
                continue;
            }

            for (double mu : mu_values) {
                double lower = mu - HALF_WIDTH;
                double upper = mu + HALF_WIDTH;

                if (LIMIT_LOWER_TO_ZERO && lower < 0.0) lower = 0.0;

                if (lower < 0.0) {
                    std::cout << "\nWarning for mu = " << mu
                              << ": lower bound is smaller than 0. If Ri cannot be negative, set LIMIT_LOWER_TO_ZERO = true.\n";
                }

                std::cout << "\n============================================================\n";
                std::cout << "Profile = " << profile.name << "\n";
                std::cout << "Generating for mu = " << mu << "\n";
                std::cout << "Ri range = [" << lower << ", " << upper << "]\n";
                std::cout << "Generation rule: Ri(mu) = Ri(mu=1) + (" << mu << " - " << BASE_MU << ")\n";

                try {
                    if (generation_mode == 1 || generation_mode == 3) {
                        const std::string direction = "left_skew";
                        std::vector<double> Ri = translate_base_dataset_to_mu(base_left, mu, lower, upper);

                        fs::path filepath = outdir / direction / profile.folder_name / make_filename(mu, lower, upper, direction);
                        save_csv(filepath, Ri);
                        append_summary(summary, profile, BASE_MU, mu, lower, upper, direction, Ri, filepath);
                        print_stats(profile.name + " / " + direction + " generated", Ri);
                        std::cout << "Output file: " << filepath.string() << "\n";
                        ++success_count;
                    }

                    if (generation_mode == 2 || generation_mode == 3) {
                        const std::string direction = "right_skew";
                        std::vector<double> Ri = translate_base_dataset_to_mu(base_right, mu, lower, upper);

                        fs::path filepath = outdir / direction / profile.folder_name / make_filename(mu, lower, upper, direction);
                        save_csv(filepath, Ri);
                        append_summary(summary, profile, BASE_MU, mu, lower, upper, direction, Ri, filepath);
                        print_stats(profile.name + " / " + direction + " generated", Ri);
                        std::cout << "Output file: " << filepath.string() << "\n";
                        ++success_count;
                    }
                } catch (const std::exception& e) {
                    ++fail_count;
                    std::cerr << "Generation failed for profile = " << profile.name
                              << ", mu = " << mu << ": " << e.what() << "\n";
                    std::cerr << "Continue to next dataset.\n";
                }
            }
        }

        std::cout << "\n============================================================\n";
        std::cout << "Batch generation completed.\n";
        std::cout << "Successful dataset files = " << success_count << "\n";
        std::cout << "Failed dataset files/groups = " << fail_count << "\n";
        std::cout << "Output folder: " << outdir.string() << "\n";
        std::cout << "Summary file : " << summary_path.string() << "\n";
        std::cout << "Folder structure example:\n";
        std::cout << "  " << (outdir / "left_skew" / "weak_skew").string() << "\n";
        std::cout << "  " << (outdir / "left_skew" / "medium_skew").string() << "\n";
        std::cout << "  " << (outdir / "left_skew" / "strong_skew").string() << "\n";
        std::cout << "  " << (outdir / "right_skew" / "weak_skew").string() << "\n";
        std::cout << "  " << (outdir / "right_skew" / "medium_skew").string() << "\n";
        std::cout << "  " << (outdir / "right_skew" / "strong_skew").string() << "\n";

    } catch (const std::exception& e) {
        std::cerr << "\nProgram error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
