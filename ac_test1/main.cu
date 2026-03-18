#include "ac_decoder.h"
#include <iostream>
#include <iomanip>
#include <cstdlib>
#include <string>

void show_usage(const char* program_name) {
    std::cout << "\nAC Decoder - Ambiguity Clustering Quantum Error Correction Decoder" << std::endl;
    std::cout << "Usage: " << program_name << " -i <input_file> [options]" << std::endl;
    std::cout << "Options: -o <out>, -b <bp_iters>, -k <stage2_K>, -e <err_rate>, -v" << std::endl;
}

bool parse_arguments(int argc, char** argv, std::string& input_file, std::string& output_file, DecoderConfig& config) {
    input_file = ""; 
    output_file = "output.txt"; 
    config.verbose = false;
    
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "-i") input_file = argv[++i];
        else if (arg == "-o") output_file = argv[++i];
        else if (arg == "-b") config.bp_iterations = std::atoi(argv[++i]);
        else if (arg == "-k") config.stage2_K = std::atoi(argv[++i]);
        else if (arg == "-e") config.phys_error_rate = std::atof(argv[++i]);
        else if (arg == "-v") config.verbose = true;
        else if (arg == "-h") { show_usage(argv[0]); return false; }
    }
    
    if (input_file.empty()) { 
        std::cerr << "Error: Input file required.\n"; 
        return false; 
    }
    return true;
}

int main(int argc, char** argv) {
    std::string input_file, output_file;
    DecoderConfig config;
    if (!parse_arguments(argc, argv, input_file, output_file, config)) return 1;

    DecoderInput input;
    if (!read_input_file(input_file, input)) {
        std::cerr << "Failed to read input file: " << input_file << std::endl;
        return 1;
    }

    if (config.verbose) {
        print_matrix_info(input);
        std::cout << "\nStarting decoding..." << std::endl;
    }

    DecoderOutput output = ac_decode(input, config);

    std::cout << "\n=== Decoding Results Summary ===" << std::endl;
    std::cout << "Status: " << output.status_message << std::endl;
    std::cout << "Match: " << (output.decoding_success ? "YES" : "NO") << std::endl;
    std::cout << "Pivots: " << output.num_pivots << " | Clusters: " << output.num_clusters << std::endl;
    
    std::cout << "\nExpected Effects : ";
    for (int val : output.expected_logical_effects) std::cout << val << " ";
    std::cout << "\nDecoded Effects  : ";
    for (int val : output.decoded_logical_effects) std::cout << val << " ";
    std::cout << std::endl;
    
    std::cout << "\n=== Performance Breakdown (ms) ===" << std::endl;
    std::cout << std::fixed << std::setprecision(3);
    std::cout << std::left;
    std::cout << std::setw(25) << "  ALLOC Time"   << ": " << std::setw(8) << std::right << output.perf.alloc_time_ms << " ms\n" << std::left;
    std::cout << std::setw(25) << "  H2D Time"     << ": " << std::setw(8) << std::right << output.perf.h2d_time_ms << " ms\n" << std::left;
    std::cout << std::setw(25) << "  D2H Time"     << ": " << std::setw(8) << std::right << output.perf.d2h_time_ms << " ms\n" << std::left;
    std::cout << "  -------------------------------------\n" << std::left;
    std::cout << std::setw(25) << "  COMPUTE (BP)" << ": " << std::setw(8) << std::right << output.perf.bp_time_ms << " ms\n" << std::left;
    std::cout << std::setw(25) << "  COMPUTE (Stage 1)" << ": " << std::setw(8) << std::right << output.perf.stage1_time_ms << " ms\n" << std::left;
    std::cout << std::setw(25) << "  COMPUTE (Stage 2)" << ": " << std::setw(8) << std::right << output.perf.stage2_time_ms << " ms\n" << std::left;
    std::cout << std::setw(25) << "  COMPUTE (Stage 3)" << ": " << std::setw(8) << std::right << output.perf.stage3_time_ms << " ms\n" << std::left;
    std::cout << std::setw(25) << "  COMPUTE (Others)"  << ": " << std::setw(8) << std::right << output.perf.compute_time_ms << " ms\n" << std::left;
    std::cout << "  -------------------------------------\n" << std::left;
    std::cout << std::setw(25) << "  TOTAL TIME"   << ": " << std::setw(8) << std::right << output.perf.total_time() << " ms\n";
    std::cout << "  -------------------------------------\n" << std::left;
    std::cout << std::setw(25) << "  CPU Launch Overhead" << ": " << std::setw(8) << std::right << output.perf.cpu_launch_time_ms << " ms (Info Only)\n" << std::left;
    std::cout << "  -------------------------------------\n" << std::left;

    write_output_file(output_file, output);
    return output.decoding_success ? 0 : 1;
}