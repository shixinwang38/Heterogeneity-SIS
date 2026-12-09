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
#include <string>
#include <vector>

namespace fs = std::filesystem;

// ===================== User settings =====================
const std::size_t N = 10000;
const double BASE_MU = 1.0;
const double HALF_WIDTH = 1;   // Ri range = [mu - 0.5, mu + 0.5]
const bool SORT_RI_BEFORE_SAVE = true;
const std::string OUTPUT_DIR = "uniform";
const unsigned long long BASE_SEED = 20260515ULL;
const int MU_FILENAME_PRECISION = 10;   // keep mu/range values like 1.401 in file names
// =========================================================

struct Stats {
    double mean = 0.0;
    double stddev = 0.0;
    double minv = 0.0;
    double maxv = 0.0;
    double mean_error = 0.0;
};

double calc_mean(const std::vector<double>& data) {
    long double sum = 0.0L;
    for (double x : data) sum += x;
    return static_cast<double>(sum / data.size());
}

Stats calc_stats(const std::vector<double>& data, double target_mu) {
    Stats s;
    s.mean = calc_mean(data);
    long double var = 0.0L;
    for (double x : data) {
        long double d = static_cast<long double>(x) - s.mean;
        var += d * d;
    }
    var /= data.size();
    s.stddev = std::sqrt(static_cast<double>(var));
    auto mm = std::minmax_element(data.begin(), data.end());
    s.minv = *mm.first;
    s.maxv = *mm.second;
    s.mean_error = s.mean - target_mu;
    return s;
}

std::string format_decimal(double x, int precision = MU_FILENAME_PRECISION) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << x;
    std::string out = oss.str();

    // Remove unnecessary trailing zeros, but keep meaningful decimals.
    // Example: 1.4010000000 -> 1.401, 1.4000000000 -> 1.4
    if (out.find('.') != std::string::npos) {
        while (!out.empty() && out.back() == '0') out.pop_back();
        if (!out.empty() && out.back() == '.') out.pop_back();
    }
    if (out == "-0") out = "0";
    return out;
}

std::vector<double> make_mu_list_manual() {
    std::cout << "Input mu list in one line, for example: 1.0 1.2 1.5 2.0\n";
    std::cout << "mu list: ";

    std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    std::string line;
    std::getline(std::cin, line);

    std::stringstream ss(line);
    std::vector<double> mus;
    double x;
    while (ss >> x) mus.push_back(x);
    return mus;
}

std::vector<double> make_mu_list_range() {
    double start, end, step;
    std::cout << "Input mu_start: ";
    std::cin >> start;
    std::cout << "Input mu_end: ";
    std::cin >> end;
    std::cout << "Input mu_step: ";
    std::cin >> step;

    std::vector<double> mus;
    if (step <= 0.0) {
        std::cerr << "Error: mu_step must be positive.\n";
        return mus;
    }

    const double eps = 1e-12;
    for (double x = start; x <= end + eps; x += step) {
        // round to avoid 1.2000000000000002 style values
        double rounded = std::round(x * 1e10) / 1e10;
        mus.push_back(rounded);
    }
    return mus;
}

// Generate a uniform distribution on [BASE_MU - HALF_WIDTH, BASE_MU + HALF_WIDTH]
// with exact sample mean = BASE_MU.
// Method: generate symmetric pairs BASE_MU - d and BASE_MU + d.
// If N is odd, add BASE_MU.
std::vector<double> generate_base_uniform_exact_mean(std::size_t n, unsigned long long seed) {
    std::vector<double> ri;
    ri.reserve(n);

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(0.0, HALF_WIDTH);

    std::size_t pair_count = n / 2;
    for (std::size_t i = 0; i < pair_count; ++i) {
        double d = dist(rng);             // d in [0, HALF_WIDTH]
        ri.push_back(BASE_MU - d);        // left side
        ri.push_back(BASE_MU + d);        // symmetric right side
    }

    if (n % 2 == 1) {
        ri.push_back(BASE_MU);
    }

    return ri;
}

// Shift base dataset to target mu.
// Ri(mu) = Ri(BASE_MU) + (mu - BASE_MU)
std::vector<double> shift_to_mu(const std::vector<double>& base, double target_mu) {
    std::vector<double> out = base;
    double shift = target_mu - BASE_MU;
    for (double& x : out) x += shift;
    return out;
}

void save_ri_csv(const std::vector<double>& ri, const fs::path& path) {
    std::ofstream fout(path);
    if (!fout) {
        throw std::runtime_error("Cannot open output file: " + path.string());
    }

    // One Ri value per line, no header. This is easy for SIS code to read.
    fout << std::fixed << std::setprecision(12);
    for (double x : ri) {
        fout << x << "\n";
    }
}

int main() {
    std::cout << "=== Generate uniform Ri datasets ===\n";
    std::cout << "N = " << N << "\n";
    std::cout << "Rule: Ri range = [mu - " << HALF_WIDTH << ", mu + " << HALF_WIDTH << "]\n";
    std::cout << "Base rule: generate mu=1 dataset first, then shift to other mu values.\n";
    std::cout << "Uniform mean is exact by symmetric-pair construction.\n";
    std::cout << "Output directory: " << OUTPUT_DIR << "\n\n";

    std::cout << "Choose mu input mode:\n";
    std::cout << "1 = manual list, for example: 1.0 1.2 1.5 2.0\n";
    std::cout << "2 = range, for example: start=1.0, end=2.0, step=0.1\n";
    std::cout << "Your choice: ";

    int mode = 0;
    std::cin >> mode;

    std::vector<double> mus;
    if (mode == 1) {
        mus = make_mu_list_manual();
    } else if (mode == 2) {
        mus = make_mu_list_range();
    } else {
        std::cerr << "Invalid input mode.\n";
        return 1;
    }

    if (mus.empty()) {
        std::cerr << "No mu values found.\n";
        return 1;
    }

    fs::path uniform_dir = OUTPUT_DIR;
    fs::create_directories(uniform_dir);

    // One base uniform dataset is used for all mu values, so every mu is a strict shift of mu=1.
    std::vector<double> base_mu1 = generate_base_uniform_exact_mean(N, BASE_SEED);

    std::cout << "\nGenerating files...\n";

    for (double mu : mus) {
        double lower = mu - HALF_WIDTH;
        double upper = mu + HALF_WIDTH;

        std::vector<double> ri = shift_to_mu(base_mu1, mu);

        if (SORT_RI_BEFORE_SAVE) {
            std::sort(ri.begin(), ri.end());
        }

        Stats st = calc_stats(ri, mu);

        std::string mu_s = format_decimal(mu);
        std::string lo_s = format_decimal(lower);
        std::string up_s = format_decimal(upper);

        std::string filename = "mu_" + mu_s + "_range_" + lo_s + "_" + up_s + "_uniform.csv";
        fs::path out_path = uniform_dir / filename;

        try {
            save_ri_csv(ri, out_path);
        } catch (const std::exception& e) {
            std::cerr << e.what() << "\n";
            return 1;
        }

        std::cout << "mu=" << mu_s
                  << " | mean=" << std::setprecision(12) << st.mean
                  << " | min=" << st.minv
                  << " | max=" << st.maxv
                  << " | saved: " << out_path.string() << "\n";
    }

    std::cout << "\nDone.\n";
    std::cout << "Data directory: " << uniform_dir.string() << "\n";

    return 0;
}
