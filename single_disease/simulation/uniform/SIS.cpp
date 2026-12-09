#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <map>

namespace fs = std::filesystem;

// ===============================
// Parameters
// ===============================
const int L = 100;
const int N = L * L;

const int T_RELAX = 3000;
const int T_MEASURE = 30000;
const int T_MAX = T_RELAX + T_MEASURE;

const int REALIZATION = 20;
const int SAVE_INTERVAL = 1;

// Fixed recovery rate: edit this value directly if needed
const double RECOVERY_RATE = 0.5;

// Ri input root directories: place this code at the same level as these folders
const std::vector<std::string> RI_ROOT_DIRS = {
    "Ri_uniform_sorted_shift_mu_output",
    "Ri_smooth_skew_sorted_shift_mu_tailrich_output"
};

// Output root directory
const std::string base_output_dir = "sis_lattice_Ri_rho_output";
const int MU_OUTPUT_PRECISION = 10;  // keep mu values like 1.401 without rounding to 1.4

// ===============================
// Utility functions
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

std::string to_lower_copy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

bool is_integer_string(const std::string& s) {
    if (s.empty()) return false;
    for (char c : s) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return false;
    }
    return true;
}

std::string format_mu(double mu) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(MU_OUTPUT_PRECISION) << mu;
    std::string out = oss.str();

    // Remove unnecessary trailing zeros while preserving real precision.
    // Example: 1.4010000000 -> 1.401, 1.4000000000 -> 1.4
    if (out.find('.') != std::string::npos) {
        while (!out.empty() && out.back() == '0') out.pop_back();
        if (!out.empty() && out.back() == '.') out.pop_back();
    }
    if (out == "-0") out = "0";
    return out;
}

std::string sanitize_filename_part(std::string s) {
    for (char& c : s) {
        if (c == '.') c = 'p';
        else if (c == '-' || c == '+' || c == ' ') c = '_';
        else if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == 'p')) c = '_';
    }
    while (!s.empty() && s.front() == '_') s.erase(s.begin());
    while (!s.empty() && s.back() == '_') s.pop_back();
    return s.empty() ? "file" : s;
}

std::string make_label_from_path(const fs::path& p) {
    std::string stem = p.stem().string();
    return sanitize_filename_part(stem);
}

double compute_mean(const std::vector<double>& values) {
    if (values.empty()) return std::numeric_limits<double>::quiet_NaN();
    double sum = std::accumulate(values.begin(), values.end(), 0.0);
    return sum / static_cast<double>(values.size());
}

double compute_std(const std::vector<double>& values, double mean_value) {
    if (values.size() <= 1) return 0.0;
    double sq_sum = 0.0;
    for (double v : values) {
        double diff = v - mean_value;
        sq_sum += diff * diff;
    }
    return std::sqrt(sq_sum / static_cast<double>(values.size() - 1));
}

// ===============================
// Build neighbors for a 2D periodic lattice
// ===============================
std::vector<std::array<int, 4>> build_neighbors(int L_value) {
    std::vector<std::array<int, 4>> neighbors;
    neighbors.reserve(L_value * L_value);

    for (int i = 0; i < L_value; ++i) {
        for (int j = 0; j < L_value; ++j) {
            int up = ((i - 1 + L_value) % L_value) * L_value + j;
            int down = ((i + 1) % L_value) * L_value + j;
            int left = i * L_value + (j - 1 + L_value) % L_value;
            int right = i * L_value + (j + 1) % L_value;
            neighbors.push_back({up, down, left, right});
        }
    }
    return neighbors;
}

// ===============================
// Extract mu from filename
// Supports forms such as mu_1.0, mu_1, and mu_1p0
// ===============================
bool extract_mu(const std::string& filename, double& mu) {
    static const std::regex pattern(R"(mu_([0-9]+(?:[\.p][0-9]+)?))");
    std::smatch match;
    if (std::regex_search(filename, match, pattern)) {
        std::string mu_str = match[1].str();
        std::replace(mu_str.begin(), mu_str.end(), 'p', '.');
        try {
            mu = std::stod(mu_str);
            return true;
        } catch (...) {
            return false;
        }
    }
    return false;
}

// ===============================
// Load Ri data
// Supports one value per line or comma-separated values.
// Header or non-numeric fields are skipped automatically.
// ===============================
std::vector<double> load_R_values(const fs::path& path) {
    std::vector<double> values;
    std::ifstream fin(path);
    if (!fin.is_open()) {
        throw std::runtime_error("Failed to open file: " + path.string());
    }

    std::string line;
    while (std::getline(fin, line)) {
        line = trim(line);
        if (line.empty()) continue;

        std::vector<std::string> parts = split(line, ',');
        for (const auto& raw : parts) {
            std::string p = trim(raw);
            if (p.empty()) continue;
            try {
                size_t pos = 0;
                double v = std::stod(p, &pos);
                std::string tail = trim(p.substr(pos));
                if (tail.empty()) values.push_back(v);
            } catch (...) {
                // Skip headers or non-numeric fields
            }
        }
    }
    return values;
}

struct RiFileInfo {
    double mu = 0.0;
    fs::path input_path;
    fs::path relative_path;
    fs::path output_dir;
    std::string file_label;
};

// ===============================
// Scan Ri csv files
// ===============================
std::vector<RiFileInfo> scan_Ri_files() {
    std::vector<RiFileInfo> files;

    for (const auto& root_name : RI_ROOT_DIRS) {
        fs::path root(root_name);
        if (!fs::exists(root)) {
            std::cout << "Notice: input directory not found, skipping: " << root.string() << "\n";
            continue;
        }
        if (!fs::is_directory(root)) {
            std::cout << "Notice: this path is not a directory, skipping: " << root.string() << "\n";
            continue;
        }

        for (const auto& entry : fs::recursive_directory_iterator(root)) {
            if (!entry.is_regular_file()) continue;
            if (entry.path().extension() != ".csv") continue;

            double mu = 0.0;
            std::string filename = entry.path().filename().string();
            if (!extract_mu(filename, mu)) {
                std::cout << "Skipping csv file because mu could not be recognized: " << entry.path().string() << "\n";
                continue;
            }

            RiFileInfo info;
            info.mu = mu;
            info.input_path = entry.path();
            info.relative_path = fs::relative(entry.path(), fs::path("."));
            info.output_dir = fs::path(base_output_dir) / info.relative_path.parent_path();
            info.file_label = make_label_from_path(entry.path());
            files.push_back(info);
        }
    }

    std::sort(files.begin(), files.end(), [](const RiFileInfo& a, const RiFileInfo& b) {
        if (a.relative_path.parent_path().string() != b.relative_path.parent_path().string()) {
            return a.relative_path.parent_path().string() < b.relative_path.parent_path().string();
        }
        if (std::abs(a.mu - b.mu) > 1e-12) return a.mu < b.mu;
        return a.relative_path.string() < b.relative_path.string();
    });

    return files;
}


bool add_index_range(
    const std::string& token,
    size_t list_size,
    std::vector<int>& selected_indices
) {
    size_t dash_pos = token.find('-');
    if (dash_pos == std::string::npos) return false;

    std::string left = trim(token.substr(0, dash_pos));
    std::string right = trim(token.substr(dash_pos + 1));
    if (!is_integer_string(left) || !is_integer_string(right)) return false;

    int start = std::stoi(left);
    int end = std::stoi(right);
    if (start > end) std::swap(start, end);

    if (start < 1 || end > static_cast<int>(list_size)) {
        throw std::runtime_error("Index range is outside the available list: " + token);
    }

    for (int idx = start; idx <= end; ++idx) selected_indices.push_back(idx - 1);
    return true;
}

bool try_parse_double(const std::string& s, double& value) {
    try {
        std::string t = trim(s);
        if (t.empty()) return false;
        std::replace(t.begin(), t.end(), 'p', '.');
        size_t pos = 0;
        value = std::stod(t, &pos);
        return trim(t.substr(pos)).empty();
    } catch (...) {
        return false;
    }
}

std::string get_Ri_group_label(const RiFileInfo& info) {
    std::string path_text = to_lower_copy(info.relative_path.string());
    if (path_text.find("right_skew") != std::string::npos) return "right_skew";
    if (path_text.find("left_skew") != std::string::npos) return "left_skew";
    if (path_text.find("uniform") != std::string::npos) return "uniform";

    fs::path parent = info.relative_path.parent_path();
    if (!parent.empty()) return sanitize_filename_part(parent.filename().string());
    return "other";
}

struct RiGroupInfo {
    std::string label;
    std::vector<int> file_indices;
};

std::vector<RiGroupInfo> build_Ri_groups(const std::vector<RiFileInfo>& all_files) {
    std::map<std::string, std::vector<int>> group_map;
    for (size_t i = 0; i < all_files.size(); ++i) {
        group_map[get_Ri_group_label(all_files[i])].push_back(static_cast<int>(i));
    }

    std::vector<RiGroupInfo> groups;
    for (auto& kv : group_map) {
        groups.push_back({kv.first, kv.second});
    }

    auto priority = [](const std::string& s) {
        if (s == "uniform") return 0;
        if (s == "right_skew") return 1;
        if (s == "left_skew") return 2;
        return 10;
    };

    std::sort(groups.begin(), groups.end(), [&](const RiGroupInfo& a, const RiGroupInfo& b) {
        int pa = priority(a.label);
        int pb = priority(b.label);
        if (pa != pb) return pa < pb;
        return a.label < b.label;
    });

    return groups;
}

std::set<std::string> choose_Ri_groups(const std::vector<RiFileInfo>& all_files) {
    auto groups = build_Ri_groups(all_files);
    std::set<std::string> selected_group_labels;

    std::cout << "\nStep 1/2: choose Ri distribution groups.\n";
    std::cout << "Available Ri groups:\n";
    for (size_t i = 0; i < groups.size(); ++i) {
        std::cout << std::setw(3) << (i + 1)
                  << ". " << groups[i].label
                  << "   files = " << groups[i].file_indices.size() << "\n";
    }

    while (true) {
        std::cout << "\nSelect Ri groups to process:\n"
                  << "  all                    use all groups\n"
                  << "  1,3                    select groups by index\n"
                  << "  1-3                    select an index range\n"
                  << "  uniform                select by group/path keyword\n"
                  << "  right_skew,left_skew   select multiple groups by keywords\n"
                  << "> ";

        std::string line;
        std::getline(std::cin, line);
        line = trim(line);

        if (line.empty()) {
            std::cout << "Empty input. Please try again.\n";
            continue;
        }

        if (to_lower_copy(line) == "all") {
            for (const auto& g : groups) selected_group_labels.insert(g.label);
            break;
        }

        std::vector<std::string> tokens = split(line, ',');
        std::vector<int> selected_indices;
        bool ok = true;

        try {
            for (const auto& token : tokens) {
                if (token.empty()) continue;

                if (add_index_range(token, groups.size(), selected_indices)) continue;

                if (is_integer_string(token)) {
                    int idx = std::stoi(token);
                    if (idx >= 1 && idx <= static_cast<int>(groups.size())) {
                        selected_indices.push_back(idx - 1);
                    } else {
                        std::cout << "Group index out of range: " << token << "\n";
                        ok = false;
                        break;
                    }
                } else {
                    std::string key = to_lower_copy(token);
                    bool found_any = false;
                    for (size_t i = 0; i < groups.size(); ++i) {
                        if (to_lower_copy(groups[i].label).find(key) != std::string::npos) {
                            selected_indices.push_back(static_cast<int>(i));
                            found_any = true;
                        }
                    }
                    if (!found_any) {
                        // Fallback: match the keyword in file paths, then collect their groups.
                        for (size_t i = 0; i < all_files.size(); ++i) {
                            std::string path_text = to_lower_copy(all_files[i].relative_path.string());
                            if (path_text.find(key) != std::string::npos) {
                                std::string label = get_Ri_group_label(all_files[i]);
                                for (size_t g = 0; g < groups.size(); ++g) {
                                    if (groups[g].label == label) selected_indices.push_back(static_cast<int>(g));
                                }
                                found_any = true;
                            }
                        }
                    }
                    if (!found_any) {
                        std::cout << "No Ri group matched keyword: " << token << "\n";
                        ok = false;
                        break;
                    }
                }
            }
        } catch (const std::exception& e) {
            std::cout << e.what() << "\n";
            ok = false;
        }

        if (!ok) continue;

        std::sort(selected_indices.begin(), selected_indices.end());
        selected_indices.erase(std::unique(selected_indices.begin(), selected_indices.end()), selected_indices.end());

        if (selected_indices.empty()) {
            std::cout << "No Ri groups selected. Please try again.\n";
            continue;
        }

        for (int idx : selected_indices) selected_group_labels.insert(groups[idx].label);
        break;
    }

    std::cout << "\nSelected Ri groups:\n";
    for (const auto& label : selected_group_labels) {
        std::cout << "  - " << label << "\n";
    }

    return selected_group_labels;
}

std::vector<RiFileInfo> choose_mu_files_from_candidates(const std::vector<RiFileInfo>& candidates) {
    std::vector<RiFileInfo> selected;
    if (candidates.empty()) return selected;

    std::cout << "\nStep 2/2: choose mu files inside the selected Ri groups.\n";
    std::cout << "Candidate mu/Ri files:\n";
    for (size_t i = 0; i < candidates.size(); ++i) {
        std::cout << std::setw(3) << (i + 1)
                  << ". mu = " << format_mu(candidates[i].mu)
                  << "   group = " << get_Ri_group_label(candidates[i])
                  << "   ->   " << candidates[i].relative_path.string() << "\n";
    }

    while (true) {
        std::cout << "\nSelect mu files to process within the selected Ri groups:\n"
                  << "  all                         process all candidate mu files\n"
                  << "  1,3,5                       select candidate files by index\n"
                  << "  1-10                        select an index range\n"
                  << "  mu:1.401,1.405              select exact mu values\n"
                  << "  mu_range:1.401,1.410        select a mu interval, inclusive\n"
                  << "  1.401,1.405                 also accepted as exact mu values\n"
                  << "  keyword                     match candidate file path by keyword\n"
                  << "> ";

        std::string line;
        std::getline(std::cin, line);
        line = trim(line);
        std::string lower_line = to_lower_copy(line);

        if (line.empty()) {
            std::cout << "Empty input. Please try again.\n";
            continue;
        }

        std::vector<int> selected_indices;
        bool ok = true;

        try {
            if (lower_line == "all") {
                for (size_t i = 0; i < candidates.size(); ++i) selected_indices.push_back(static_cast<int>(i));
            } else if (lower_line.rfind("mu_range:", 0) == 0) {
                std::string rest = trim(line.substr(std::string("mu_range:").size()));
                std::vector<std::string> parts = split(rest, ',');
                if (parts.size() != 2) {
                    throw std::runtime_error("Invalid mu_range format. Use: mu_range:1.401,1.410");
                }
                double a = 0.0, b = 0.0;
                if (!try_parse_double(parts[0], a) || !try_parse_double(parts[1], b)) {
                    throw std::runtime_error("Invalid mu_range values. Use numeric values such as: mu_range:1.401,1.410");
                }
                if (a > b) std::swap(a, b);
                for (size_t i = 0; i < candidates.size(); ++i) {
                    if (candidates[i].mu + 1e-12 >= a && candidates[i].mu - 1e-12 <= b) {
                        selected_indices.push_back(static_cast<int>(i));
                    }
                }
                if (selected_indices.empty()) {
                    std::cout << "No candidate files matched mu range: " << format_mu(a) << " to " << format_mu(b) << "\n";
                    ok = false;
                }
            } else {
                std::string work_line = line;
                bool mu_prefix_mode = false;
                if (lower_line.rfind("mu:", 0) == 0) {
                    work_line = trim(line.substr(std::string("mu:").size()));
                    mu_prefix_mode = true;
                }

                std::vector<std::string> tokens = split(work_line, ',');
                for (const auto& token : tokens) {
                    if (token.empty()) continue;

                    if (!mu_prefix_mode && add_index_range(token, candidates.size(), selected_indices)) {
                        continue;
                    }

                    if (!mu_prefix_mode && is_integer_string(token)) {
                        int idx = std::stoi(token);
                        if (idx >= 1 && idx <= static_cast<int>(candidates.size())) {
                            selected_indices.push_back(idx - 1);
                        } else {
                            std::cout << "Candidate index out of range: " << token << "\n";
                            ok = false;
                            break;
                        }
                    } else {
                        double mu_value = 0.0;
                        if (try_parse_double(token, mu_value)) {
                            bool found_any_mu = false;
                            for (size_t i = 0; i < candidates.size(); ++i) {
                                if (std::abs(candidates[i].mu - mu_value) <= 1e-9) {
                                    selected_indices.push_back(static_cast<int>(i));
                                    found_any_mu = true;
                                }
                            }
                            if (!found_any_mu) {
                                std::cout << "No candidate files matched mu = " << format_mu(mu_value) << "\n";
                                ok = false;
                                break;
                            }
                        } else {
                            if (mu_prefix_mode) {
                                std::cout << "Invalid mu value: " << token << "\n";
                                ok = false;
                                break;
                            }

                            std::string key = to_lower_copy(token);
                            bool found_any_keyword = false;
                            for (size_t i = 0; i < candidates.size(); ++i) {
                                std::string path_text = to_lower_copy(candidates[i].relative_path.string());
                                if (path_text.find(key) != std::string::npos) {
                                    selected_indices.push_back(static_cast<int>(i));
                                    found_any_keyword = true;
                                }
                            }
                            if (!found_any_keyword) {
                                std::cout << "No candidate files matched keyword: " << token << "\n";
                                ok = false;
                                break;
                            }
                        }
                    }
                }
            }
        } catch (const std::exception& e) {
            std::cout << e.what() << "\n";
            ok = false;
        }

        if (!ok) continue;

        std::sort(selected_indices.begin(), selected_indices.end());
        selected_indices.erase(std::unique(selected_indices.begin(), selected_indices.end()), selected_indices.end());

        if (selected_indices.empty()) {
            std::cout << "No mu files selected. Please try again.\n";
            continue;
        }

        for (int idx : selected_indices) selected.push_back(candidates[idx]);
        break;
    }

    std::cout << "\nFinal mu/Ri files selected for processing:\n";
    for (size_t i = 0; i < selected.size(); ++i) {
        std::cout << std::setw(3) << (i + 1)
                  << ". mu = " << format_mu(selected[i].mu)
                  << "   group = " << get_Ri_group_label(selected[i])
                  << "   ->   " << selected[i].relative_path.string() << "\n";
    }

    return selected;
}

std::vector<RiFileInfo> choose_Ri_files(const std::vector<RiFileInfo>& all_files) {
    std::vector<RiFileInfo> selected;
    if (all_files.empty()) return selected;

    std::cout << "\nDetected total usable Ri csv files: " << all_files.size() << "\n";

    auto selected_groups = choose_Ri_groups(all_files);
    if (selected_groups.empty()) return selected;

    std::vector<RiFileInfo> candidates;
    for (const auto& f : all_files) {
        if (selected_groups.count(get_Ri_group_label(f)) > 0) {
            candidates.push_back(f);
        }
    }

    std::sort(candidates.begin(), candidates.end(), [](const RiFileInfo& a, const RiFileInfo& b) {
        std::string ga = get_Ri_group_label(a);
        std::string gb = get_Ri_group_label(b);
        if (ga != gb) return ga < gb;
        if (std::abs(a.mu - b.mu) > 1e-12) return a.mu < b.mu;
        return a.relative_path.string() < b.relative_path.string();
    });

    if (candidates.empty()) {
        std::cout << "No candidate files found inside the selected Ri groups.\n";
        return selected;
    }

    return choose_mu_files_from_candidates(candidates);
}

int ask_parallel_jobs(size_t selected_count) {
    unsigned int hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 1;

    while (true) {
        std::cout << "\nEnter the number of Ri/mu files to run in parallel:\n"
                  << "  Detected hardware threads: " << hw << "\n"
                  << "  Selected file count: " << selected_count << "\n"
                  << "  Recommended test values: 4, 8, or 12.\n"
                  << "> ";

        std::string line;
        std::getline(std::cin, line);
        line = trim(line);
        if (line.empty()) {
            std::cout << "Empty input. Please try again.\n";
            continue;
        }
        if (!is_integer_string(line)) {
            std::cout << "Please enter a positive integer.\n";
            continue;
        }

        int jobs = std::stoi(line);
        if (jobs <= 0) {
            std::cout << "The parallel job count must be greater than 0.\n";
            continue;
        }
        if (jobs > static_cast<int>(selected_count)) jobs = static_cast<int>(selected_count);
        if (jobs < 1) jobs = 1;
        return jobs;
    }
}

// ===============================
// Simulation result structure
// ===============================
struct SimulationResult {
    bool success = false;
    std::string error_message;

    double mu = 0.0;
    std::string file_label;
    fs::path input_path;
    fs::path relative_path;
    fs::path output_dir;
    fs::path temp_timeseries_path;
    fs::path temp_avg_each_path;

    double overall_avg_rho = std::numeric_limits<double>::quiet_NaN();
    double overall_std_rho_all_points = std::numeric_limits<double>::quiet_NaN();
    double mean_std_rho_over_realizations = std::numeric_limits<double>::quiet_NaN();
    double std_avg_rho_across_realizations = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> realization_avg_rho;
    std::vector<double> realization_std_rho;
};

SimulationResult run_one_Ri_file(
    const RiFileInfo& info,
    const std::vector<std::array<int, 4>>& neighbors,
    uint64_t seed,
    int job_index,
    int total_jobs,
    std::mutex& cout_mutex
) {
    SimulationResult result;
    result.mu = info.mu;
    result.file_label = info.file_label;
    result.input_path = info.input_path;
    result.relative_path = info.relative_path;
    result.output_dir = info.output_dir;

    try {
        fs::create_directories(info.output_dir);
        fs::path tmp_dir = info.output_dir / "_tmp_parallel";
        fs::create_directories(tmp_dir);

        std::string temp_prefix = info.file_label + "__mu_" + sanitize_filename_part(format_mu(info.mu));
        result.temp_timeseries_path = tmp_dir / (temp_prefix + "__timeseries.tmp.csv");
        result.temp_avg_each_path = tmp_dir / (temp_prefix + "__avg_each.tmp.csv");

        std::ofstream fout_timeseries(result.temp_timeseries_path);
        std::ofstream fout_avg_each(result.temp_avg_each_path);
        if (!fout_timeseries.is_open() || !fout_avg_each.is_open()) {
            throw std::runtime_error("Failed to create temporary output files in: " + tmp_dir.string());
        }

        std::vector<double> R_values = load_R_values(info.input_path);
        if (static_cast<int>(R_values.size()) != N) {
            std::ostringstream oss;
            oss << "Invalid Ri data length: " << info.relative_path.string()
                << "; loaded length = " << R_values.size()
                << "; required length = " << N;
            throw std::runtime_error(oss.str());
        }

        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> uni01(0.0, 1.0);
        std::uniform_int_distribution<int> rand_node(0, N - 1);

        std::vector<double> rho_collect_all;
        rho_collect_all.reserve(static_cast<size_t>(T_MEASURE) * REALIZATION);
        result.realization_avg_rho.reserve(REALIZATION);
        result.realization_std_rho.reserve(REALIZATION);

        {
            std::lock_guard<std::mutex> lock(cout_mutex);
            std::cout << "\n==== [" << job_index << "/" << total_jobs << "] Started processing "
                      << info.relative_path.string()
                      << " | mu = " << format_mu(info.mu) << " ====\n";
        }

        for (int r_id = 0; r_id < REALIZATION; ++r_id) {
            {
                std::lock_guard<std::mutex> lock(cout_mutex);
                std::cout << "[" << job_index << "/" << total_jobs << "] "
                          << info.file_label
                          << " | realization " << (r_id + 1) << "/" << REALIZATION << "\n";
            }

            std::vector<double> R_perm = R_values;
            std::shuffle(R_perm.begin(), R_perm.end(), rng);

            std::vector<double> lambdas(N);
            for (int i = 0; i < N; ++i) {
                lambdas[i] = R_perm[i] * RECOVERY_RATE / 4.0;
                if (lambdas[i] < 0.0) lambdas[i] = 0.0;
                if (lambdas[i] > 1.0) lambdas[i] = 1.0;
            }

            std::vector<unsigned char> state(N, 1);
            std::vector<unsigned char> new_infected_flag(N, 0);
            std::vector<unsigned char> new_state(N, 0);
            std::vector<double> rho_collect_one;
            rho_collect_one.reserve(T_MEASURE);

            for (int t = 0; t < T_MAX; ++t) {
                if (t % 10000 == 0) {
                    std::lock_guard<std::mutex> lock(cout_mutex);
                    double progress = 100.0 * static_cast<double>(t) / static_cast<double>(T_MAX);
                    std::cout << "    [" << job_index << "/" << total_jobs << "] "
                              << info.file_label
                              << " | r " << (r_id + 1) << "/" << REALIZATION
                              << " | step " << t << "/" << T_MAX
                              << " (" << std::fixed << std::setprecision(1) << progress << "%)\n";
                }

                int infected_count = 0;
                for (int i = 0; i < N; ++i) infected_count += state[i];

                if (infected_count == 0) {
                    state[rand_node(rng)] = 1;
                }

                std::fill(new_infected_flag.begin(), new_infected_flag.end(), 0);

                for (int i = 0; i < N; ++i) {
                    if (state[i] == 0) {
                        int infected_neighbors = 0;
                        infected_neighbors += state[neighbors[i][0]];
                        infected_neighbors += state[neighbors[i][1]];
                        infected_neighbors += state[neighbors[i][2]];
                        infected_neighbors += state[neighbors[i][3]];

                        if (infected_neighbors > 0) {
                            double prob = 1.0 - std::pow(1.0 - lambdas[i], infected_neighbors);
                            if (uni01(rng) < prob) new_infected_flag[i] = 1;
                        }
                    }
                }

                std::fill(new_state.begin(), new_state.end(), 0);
                for (int i = 0; i < N; ++i) {
                    if (state[i] == 1) {
                        if (uni01(rng) >= RECOVERY_RATE) {
                            new_state[i] = 1;
                        }
                    }
                    if (new_infected_flag[i] == 1) {
                        new_state[i] = 1;
                    }
                }
                state.swap(new_state);

                if (t >= T_RELAX) {
                    int infected_now = 0;
                    for (int i = 0; i < N; ++i) infected_now += state[i];
                    double rho = static_cast<double>(infected_now) / static_cast<double>(N);

                    rho_collect_all.push_back(rho);
                    rho_collect_one.push_back(rho);

                    if ((t - T_RELAX) % SAVE_INTERVAL == 0) {
                        fout_timeseries << format_mu(info.mu)
                                        << "," << info.file_label
                                        << "," << (r_id + 1)
                                        << "," << t
                                        << "," << std::setprecision(10) << rho << "\n";
                    }
                }
            }

            double avg_one = compute_mean(rho_collect_one);
            double std_one = compute_std(rho_collect_one, avg_one);
            result.realization_avg_rho.push_back(avg_one);
            result.realization_std_rho.push_back(std_one);

            fout_avg_each << format_mu(info.mu)
                          << "," << info.file_label
                          << "," << (r_id + 1)
                          << "," << std::setprecision(10) << avg_one
                          << "," << std::setprecision(10) << std_one << "\n";
        }

        if (!rho_collect_all.empty()) {
            result.overall_avg_rho = compute_mean(rho_collect_all);
            result.overall_std_rho_all_points = compute_std(rho_collect_all, result.overall_avg_rho);
        }
        if (!result.realization_std_rho.empty()) {
            result.mean_std_rho_over_realizations = compute_mean(result.realization_std_rho);
        }
        if (!result.realization_avg_rho.empty()) {
            result.std_avg_rho_across_realizations = compute_std(
                result.realization_avg_rho,
                compute_mean(result.realization_avg_rho)
            );
        }

        result.success = true;
        {
            std::lock_guard<std::mutex> lock(cout_mutex);
            std::cout << "==== [" << job_index << "/" << total_jobs << "] Finished "
                      << info.relative_path.string() << " ====\n";
        }
    } catch (const std::exception& e) {
        result.success = false;
        result.error_message = e.what();
        std::lock_guard<std::mutex> lock(cout_mutex);
        std::cout << "\nError: failed to process file: " << info.relative_path.string() << "\n"
                  << "Reason: " << result.error_message << "\n";
    }

    return result;
}

std::vector<SimulationResult> run_parallel(
    const std::vector<RiFileInfo>& selected_files,
    const std::vector<std::array<int, 4>>& neighbors,
    int parallel_jobs
) {
    std::vector<SimulationResult> results(selected_files.size());
    std::atomic<size_t> next_index(0);
    std::mutex cout_mutex;

    std::random_device rd;
    uint64_t base_seed = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());

    auto worker = [&](int worker_id) {
        while (true) {
            size_t idx = next_index.fetch_add(1);
            if (idx >= selected_files.size()) break;

            uint64_t seed = base_seed
                ^ (static_cast<uint64_t>(idx + 1) * 0x9E3779B97F4A7C15ULL)
                ^ (static_cast<uint64_t>(worker_id + 1) * 0xBF58476D1CE4E5B9ULL);

            results[idx] = run_one_Ri_file(
                selected_files[idx],
                neighbors,
                seed,
                static_cast<int>(idx + 1),
                static_cast<int>(selected_files.size()),
                cout_mutex
            );
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(parallel_jobs);
    for (int i = 0; i < parallel_jobs; ++i) {
        threads.emplace_back(worker, i);
    }
    for (auto& th : threads) th.join();

    return results;
}

void append_file_body(const fs::path& src, std::ofstream& dst) {
    std::ifstream fin(src);
    if (!fin.is_open()) return;
    std::string line;
    while (std::getline(fin, line)) {
        dst << line << "\n";
    }
}

void merge_outputs(const std::vector<SimulationResult>& results) {
    std::map<std::string, std::vector<SimulationResult>> grouped;
    for (const auto& r : results) {
        if (!r.success) continue;
        grouped[r.output_dir.string()].push_back(r);
    }

    for (auto& kv : grouped) {
        fs::path output_dir(kv.first);
        auto& group_results = kv.second;

        std::sort(group_results.begin(), group_results.end(), [](const SimulationResult& a, const SimulationResult& b) {
            if (std::abs(a.mu - b.mu) > 1e-12) return a.mu < b.mu;
            return a.file_label < b.file_label;
        });

        fs::create_directories(output_dir);
        fs::path timeseries_path = output_dir / "timeseries_all_mu.csv";
        fs::path avg_each_path = output_dir / "avg_each_realization_mu.csv";
        fs::path avg_all_path = output_dir / "avg_all_mu.csv";
        fs::path index_path = output_dir / "Ri_file_index.csv";

        std::ofstream fout_timeseries(timeseries_path);
        std::ofstream fout_avg_each(avg_each_path);
        std::ofstream fout_avg(avg_all_path);
        std::ofstream fout_index(index_path);

        if (!fout_timeseries.is_open() || !fout_avg_each.is_open() || !fout_avg.is_open() || !fout_index.is_open()) {
            throw std::runtime_error("Failed to create merged output files in: " + output_dir.string());
        }

        fout_timeseries << "mu,file_label,realization,step,rho\n";
        fout_avg_each << "mu,file_label,realization,avg_rho,std_rho\n";
        fout_avg << "mu,file_label,avg_rho,std_rho_all_points,mean_std_rho_over_realizations,std_avg_rho_across_realizations\n";
        fout_index << "mu,file_label,input_file\n";

        for (const auto& r : group_results) {
            append_file_body(r.temp_timeseries_path, fout_timeseries);
            append_file_body(r.temp_avg_each_path, fout_avg_each);

            fout_avg << format_mu(r.mu)
                     << "," << r.file_label
                     << "," << std::setprecision(10) << r.overall_avg_rho
                     << "," << std::setprecision(10) << r.overall_std_rho_all_points
                     << "," << std::setprecision(10) << r.mean_std_rho_over_realizations
                     << "," << std::setprecision(10) << r.std_avg_rho_across_realizations << "\n";

            fout_index << format_mu(r.mu)
                       << "," << r.file_label
                       << "," << r.relative_path.string() << "\n";
        }

        // Clean temporary files
        fs::path tmp_dir = output_dir / "_tmp_parallel";
        if (fs::exists(tmp_dir)) {
            std::error_code ec;
            fs::remove_all(tmp_dir, ec);
        }

        std::cout << "\nOutput completed: " << output_dir.string() << "\n"
                  << "  1. timeseries_all_mu.csv\n"
                  << "  2. avg_each_realization_mu.csv\n"
                  << "  3. avg_all_mu.csv\n"
                  << "  4. Ri_file_index.csv\n";
    }
}

// ===============================
// Main program
// ===============================
int main() {
    try {
        if (RECOVERY_RATE < 0.0 || RECOVERY_RATE > 1.0) {
            throw std::runtime_error("RECOVERY_RATE must be in the range [0, 1].");
        }

        std::cout << "2D lattice SIS model: auto-detect Ri files + parallel mu/Ri processing + rho-only output\n";
        std::cout << "Network size: L = " << L << ", N = " << N << "\n";
        std::cout << "Recovery rate = " << RECOVERY_RATE << "\n";
        std::cout << "Output root directory: " << fs::absolute(base_output_dir).string() << "\n";
        std::cout << "Scanning the following Ri root directories:\n";
        for (const auto& root : RI_ROOT_DIRS) {
            std::cout << "  - " << fs::absolute(root).string() << "\n";
        }

        fs::create_directories(base_output_dir);
        const auto neighbors = build_neighbors(L);

        auto all_files = scan_Ri_files();
        if (all_files.empty()) {
            std::cout << "\nNo usable Ri csv files were found.\n"
                      << "Please make sure this code is in the same directory level as:\n"
                      << "  Ri_uniform_sorted_shift_mu_output/\n"
                      << "  Ri_smooth_skew_sorted_shift_mu_tailrich_output/\n"
                      << "Also make sure csv filenames contain mu_, for example: mu_1.0_range_0.0_2.0_uniform.csv.\n";
            return 0;
        }

        auto selected_files = choose_Ri_files(all_files);
        if (selected_files.empty()) {
            std::cout << "No Ri files selected. Program terminated.\n";
            return 0;
        }

        int parallel_jobs = ask_parallel_jobs(selected_files.size());

        std::cout << "\nRun plan:\n";
        std::cout << "  Selected file count: " << selected_files.size() << "\n";
        std::cout << "  Parallel job count: " << parallel_jobs << "\n";
        std::cout << "  Output content: rho statistics only; R_detail/R_stats will not be generated.\n";
        std::cout << "\nStarting parallel simulation.\n";

        auto results = run_parallel(selected_files, neighbors, parallel_jobs);
        merge_outputs(results);

        int success_count = 0;
        int fail_count = 0;
        for (const auto& r : results) {
            if (r.success) ++success_count;
            else ++fail_count;
        }

        std::cout << "\nAll tasks finished.\n";
        std::cout << "Succeeded: " << success_count << " files\n";
        std::cout << "Failed: " << fail_count << " files\n";

        if (fail_count > 0) {
            std::cout << "\nFailed file list:\n";
            for (const auto& r : results) {
                if (!r.success) {
                    std::cout << "  - " << r.relative_path.string()
                              << " | " << r.error_message << "\n";
                }
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Program error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
