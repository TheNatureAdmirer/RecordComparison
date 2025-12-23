#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <chrono>
#include <iostream>
#include <utility>
#include <algorithm>
#include <cctype>
#include <unordered_map>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <thread>
#include <mutex>
#include <cuda.h>
#include <cuda_runtime.h>
#include <random>

// Macros for convenience
#define MEASURE_EXECUTION(func, ...) \
    measureExecution(#func, func, __VA_ARGS__)

#define CUDA_CHECK(val) \
    checkCudaError((val), __FILE__, __LINE__)

// Function to enable measurement of vector clearing
template <typename T>
bool cleanVector(std::vector<std::vector<T>>& vectorToClean) {
    vectorToClean.clear();
    vectorToClean.shrink_to_fit();
    return true;
}

// Function to check errors in CUDA runtime calls
inline void checkCudaError(cudaError_t result, const char* file, int line) {
    if (result != cudaSuccess) {
        std::cerr << "CUDA Runtime Error: "
            << cudaGetErrorString(result)
            << " at " << file << ":" << line << std::endl;
        std::exit(EXIT_FAILURE);
    }
}

/**
 * Summary:
 *    Measures execution time of a callable, prints the function name and
 *    execution duration, and returns the callable’s return value.
 *
 * Params:
 *    funcName - Name of the function as a string literal.
 *    func     - The callable to execute.
 *    args     - Arguments forwarded to the callable.
 *
 * Return:
 *    Whatever the wrapped callable returns.
 */
template <typename Func, typename... Args>
auto measureExecution(const char* funcName, Func func, Args&&... args)
{
    auto start = std::chrono::high_resolution_clock::now();
    auto result = func(std::forward<Args>(args)...);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

    std::cout << funcName << " execution time: " << duration / 1000.0 << " s" << std::endl;

    return result;
}

/**
 * Summary:
 *    Creates synthetic data for benchmarking.
 *
 * Params:
 *    numRows          - Quantity of rows of data to generate, excluding the header
 *    numColumns       - Quantity of columns of data to generate, excluding the ID column
 *    uniquesPerColumn - Quantity of unique values to generate for each column of data
 *    skewPerColumn    - Controls the skewness of each column
 *
 * Return:
 *    A new 2D vector of string with the generated data.
 */
std::vector<std::vector<std::string>> generateSyntheticTextData(
    int numRows,
    int numColumns,
    const std::vector<int>& uniquesPerColumn,
    const std::vector<double>& skewPerColumn)
{
    // Validate column counts
    if (numColumns <= 0 || numRows <= 0) {
        std::cout << "Invalid input: numRows and numColumns must be > 0." << std::endl;
        return {};
    }

    if (uniquesPerColumn.size() < static_cast<size_t>(numColumns)) {
        std::cout << "Warning: uniquesPerColumn has fewer entries than numColumns. "
            << "Missing columns will default to 1 unique value." << std::endl;
    }

    if (uniquesPerColumn.size() > static_cast<size_t>(numColumns)) {
        std::cout << "Warning: uniquesPerColumn has extra entries. They will be ignored." << std::endl;
    }

    if (skewPerColumn.size() < static_cast<size_t>(numColumns)) {
        std::cout << "Warning: skewPerColumn has fewer entries than numColumns. "
            << "Missing columns will use a default skew of 1.0." << std::endl;
    }

    if (skewPerColumn.size() > static_cast<size_t>(numColumns)) {
        std::cout << "Warning: skewPerColumn has extra entries. They will be ignored." << std::endl;
    }

    // Prepare output table
    std::vector<std::vector<std::string>> output;
    output.reserve(numRows + 1);

    // Build header row
    std::vector<std::string> header;
    header.reserve(numColumns + 1);
    header.push_back("ID");
    for (int c = 1; c <= numColumns; c++) {
        header.push_back("Column " + std::to_string(c));
    }
    output.push_back(std::move(header));

    // Random engine
    std::random_device rd;
    std::mt19937 rng(rd());

    // Pre-generate probability distributions per column
    std::vector<std::vector<double>> probabilityTables(numColumns);
    for (int col = 0; col < numColumns; col++) {
        int uniqueCount = 1;
        if (col < static_cast<int>(uniquesPerColumn.size())) {
            uniqueCount = std::max(1, uniquesPerColumn[col]);
        }

        double skew = 1.0;
        if (col < static_cast<int>(skewPerColumn.size())) {
            skew = std::max(0.01, skewPerColumn[col]);
        }

        // Build a skewed distribution by assigning weights proportional to 1 / (rank^skew)
        std::vector<double> weights(uniqueCount);
        double sum = 0.0;
        for (int i = 0; i < uniqueCount; i++) {
            double w = 1.0 / std::pow(static_cast<double>(i + 1), skew);
            weights[i] = w;
            sum += w;
        }
        for (double& w : weights) {
            w /= sum;
        }
        probabilityTables[col] = std::move(weights);
    }

    // Build cumulative distributions for efficient sampling
    std::vector<std::vector<double>> cumulativeTables(numColumns);
    for (int col = 0; col < numColumns; col++) {
        const auto& probs = probabilityTables[col];
        std::vector<double> cumulative(probs.size());
        double running = 0.0;
        for (size_t i = 0; i < probs.size(); i++) {
            running += probs[i];
            cumulative[i] = running;
        }
        cumulativeTables[col] = std::move(cumulative);
    }

    // Generate rows
    for (int r = 1; r <= numRows; r++) {
        std::vector<std::string> row;
        row.reserve(numColumns + 1);

        // ID column
        row.push_back(std::to_string(r));

        // Other columns
        for (int col = 0; col < numColumns; col++) {
            const auto& cumulative = cumulativeTables[col];
            std::uniform_real_distribution<double> dist(0.0, 1.0);
            double x = dist(rng);

            // Binary search for bucket
            auto it = std::lower_bound(cumulative.begin(), cumulative.end(), x);
            int valueIndex = static_cast<int>(it - cumulative.begin());

            row.push_back("Value " + std::to_string(valueIndex + 1));
        }

        output.push_back(std::move(row));
    }

    return output;
}

/**
 * Summary:
 *    Compares pairs of material rows on the GPU and records positions where their
 *    values differ. Each thread processes one unique pair of materials, detects
    mismatches up to a specified limit, and stores the comparison result if it
 *    falls within the allowed difference threshold.
 *
 * Params:
 *    materialData        - Pointer to the flattened matrix of material attributes.
 *    materialList        - Pointer to the list mapping row indices to material IDs.
 *    differenceResults   - Output buffer where comparison results are stored.
 *    qMaterials          - Total number of materials (rows).
 *    qComparisons        - Total number of unique row-pair comparisons to perform.
 *    maxDiff             - Maximum number of differences allowed for storing a result.
 *    differenceIndex     - Atomic counter tracking the number of stored results.
 *    maxStorableResults  - Maximum number of results the output buffer can hold.
 *
 * Return:
 *    None. Results are written into differenceResults, and the stored count is
 *    updated through differenceIndex.
 */
__global__ void compareRowsCuda(const int* materialData, const int* materialList, int* differenceResults, int qMaterials, int maxDiff, int* differenceIndex, int maxStorableResults) {
    int tid = threadIdx.x + (blockIdx.x * blockDim.x);
    if (tid >= qMaterials) return;

    int leftMaterial[32];
    int rightMaterial[4];

    // Load left material data using 128‑bit vector loads
    const int4* src4 = reinterpret_cast<const int4*>(&materialData[tid * 32]); int4* dst4 = reinterpret_cast<int4*>(leftMaterial);
#pragma unroll
    for (int k = 0; k < 8; k++) {
        dst4[k] = src4[k];
    }

    // After copying the left material data entirely, reinterpret the pointer for right material data once
    const int4* srcr4 = reinterpret_cast<const int4*>(&materialData[0]); int4* dstr4 = reinterpret_cast<int4*>(rightMaterial);

    // iterate over each of the rest of materials
    for (int j = tid + 1; j < qMaterials; j++) {

        int differenceCount = 0;
        int differencePositions[5] = { -1, -1, -1, -1, -1 };
        bool earlyExit = false;

        // Each material starts at 32 integers (8 * 128 bit space)
        int materialOffset = j * 8;
#pragma unroll

        for (int k = 0; k < 8; k++) {
            dstr4[0] = srcr4[materialOffset + k];
            int baseIndex = k * 4;

#pragma unroll
            for (int i = 0; i < 4; i++) {
                if (leftMaterial[baseIndex + i] != rightMaterial[i])
                {
                    differencePositions[differenceCount] = baseIndex + i;
                    differenceCount++;

                    if (differenceCount > maxDiff) {
                        earlyExit = true;
                        break;
                    }
                }

            }
            if (earlyExit) {
                break;
            }

        }

        // Only store if within allowed difference count
        if (differenceCount <= maxDiff) {
            int outIndex = atomicAdd(differenceIndex, 1);

            int resultSize = 3 + maxDiff;
            int base = outIndex * resultSize;

            differenceResults[base] = materialList[tid];
            differenceResults[base + 1] = materialList[j];
            differenceResults[base + 2] = differenceCount;

            for (int i = 3; i < resultSize; i++) {
                differenceResults[base + i] = differencePositions[i - 3];
            }
        }
    }
}

// Helper: trim leading and trailing whitespace
static inline std::string trim(const std::string& s)
{
    size_t start = s.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) {
        return "";
    }
    size_t end = s.find_last_not_of(" \t\r\n");
    return s.substr(start, end - start + 1);
}

/**
 * Summary:
 *    Reads a CSV file and loads its contents into a header vector and a 2D
 *    vector of data rows, ensuring each row contains exactly 33 columns and
 *    trimming whitespace from every cell.
 *
 * Params:
 *    filePath  - Full path to the CSV file.
 *    header    - Output vector receiving the column names.
 *    rows      - Output 2D vector receiving the data rows.
 *
 * Return:
 *    true  - File successfully opened and processed.
 *    false - File could not be opened.
 */
bool readCSV(
    const std::string& filePath,
    std::vector<std::string>& header,
    std::vector<std::vector<std::string>>& rows)
{
    const std::size_t expectedColumns = 33;

    std::ifstream file(filePath);
    if (!file.is_open()) {
        return false;
    }

    std::string line;

    // Read header
    if (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string cell;

        while (std::getline(ss, cell, ',')) {
            header.push_back(trim(cell));
        }

        // Normalize header
        if (header.size() < expectedColumns) {
            header.resize(expectedColumns, "");
        }
        else if (header.size() > expectedColumns) {
            header.resize(expectedColumns);
        }
    }

    // Read remaining rows
    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string cell;
        std::vector<std::string> row;

        while (std::getline(ss, cell, ',')) {
            row.push_back(trim(cell));
        }

        // Normalize row
        if (row.size() < expectedColumns) {
            row.resize(expectedColumns, "");
        }
        else if (row.size() > expectedColumns) {
            row.resize(expectedColumns);
        }

        rows.push_back(row);
    }

    return true;
}

/**
 * Summary:
 *    Transposes a 2D vector of elements of any type T. Rows become columns
 *    and columns become rows.
 *
 * Remarks:
 *    This function assumes all rows in the input matrix have consistent
 *    lengths. If the input data is irregular, behavior may be undefined.
 *
 * Params:
 *    data  - Input matrix represented as a vector of vector of type T.
 *
 * Return:
 *    A new 2D vector of type T representing the transposed matrix.
 */
template <typename T>
std::vector<std::vector<T>> transposeMatrix(
    const std::vector<std::vector<T>>& data)
{
    if (data.empty()) {
        return {};
    }

    const size_t rows = data.size();
    const size_t cols = data[0].size();

    std::vector<std::vector<T>> transposed(cols, std::vector<T>(rows));

    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            transposed[c][r] = data[r][c];
        }
    }

    return transposed;
}

/**
 * Summary:
 *    Converts a transposed string matrix into an integer‑encoded representation.
 *    For each column (now a vector of strings), a unique integer ID is assigned
 *    starting at 0 for the first encountered string, 1 for the next, and so on.
 *
 * Remarks:
 *    The function generates:
 *      - A 2D vector of integer‑encoded data.
 *      - A vector of string→int maps (one per column).
 *      - A vector of int→string maps (one per column).
 *
 * Params:
 *    transposedData  - The input matrix, where each inner vector represents
 *                      a column of string values.
 *    stringToIntMaps - Output vector of unordered_map<string,int> for all columns.
 *    intToStringMaps - Output vector of unordered_map<int,string> for all columns.
 *
 * Return:
 *    A 2D vector of integers where each string is replaced by its assigned ID.
 */
std::vector<std::vector<int>> encodeTransposedData(
    const std::vector<std::vector<std::string>>& transposedData,
    std::vector<std::unordered_map<std::string, int>>& stringToIntMaps,
    std::vector<std::unordered_map<int, std::string>>& intToStringMaps)
{
    std::vector<std::vector<int>> encoded;

    if (transposedData.empty()) {
        return encoded;
    }

    size_t numColumns = transposedData.size();
    size_t numRows = transposedData[0].size();

    stringToIntMaps.resize(numColumns);
    intToStringMaps.resize(numColumns);
    encoded.resize(numColumns, std::vector<int>(numRows));

    for (size_t col = 0; col < numColumns; ++col) {

        auto& colMapSI = stringToIntMaps[col];
        auto& colMapIS = intToStringMaps[col];

        int nextId = 0;

        for (size_t row = 0; row < numRows; ++row) {
            const std::string& value = transposedData[col][row];

            auto it = colMapSI.find(value);

            if (it == colMapSI.end()) {
                // Assign a new integer ID
                colMapSI[value] = nextId;
                colMapIS[nextId] = value;
                encoded[col][row] = nextId;
                nextId++;
            }
            else {
                // Use existing ID
                encoded[col][row] = it->second;
            }
        }
    }

    return encoded;
}

/**
 * Summary:
 *    Translates each row of an integer result matrix into CSV text and writes it
 *    directly to a file in a single pass. The first two integer fields of each
 *    row are translated using columnMaps[0]; all remaining fields are converted
 *    with std::tostring. Rows are appended to an internal buffer, which is
 *    flushed to the output file whenever it reaches the configured size
 *    threshold. This avoids storing the full translated matrix in memory.
 *
 * Params:
 *    intMatrix      - Vector of rows, where each row contains integer fields
 *                     representing comparison results.
 *    columnMaps     - Vector of unorderedmaps used for column‑specific
 *                     translations. Only columnMaps[0] is used.
 *    filePath       - Path of the CSV file to create or overwrite.
 *    flushThreshold - Maximum buffer size in bytes before the accumulated CSV
 *                     text is written to the file. Larger values reduce the
 *                     number of write operations.
 *
 * Return:
 *    True if the file was successfully opened and written. False if the file
 *    could not be opened.
 */
bool translateAndWriteCsv(
    const std::vector<std::vector<int>>& intMatrix,
    const std::vector<std::unordered_map<int, std::string>>& columnMaps,
    const std::string& filePath,
    size_t flushThreshold = 1 << 20   // 1 MB
)
{
    std::ofstream out(filePath, std::ios::out | std::ios::binary);
    if (!out.is_open()) {
        return false;
    }

    const auto& idMap = columnMaps[0];
    std::string buffer;
    buffer.reserve(flushThreshold);

    for (const auto& row : intMatrix) {
        // build one CSV line
        for (size_t k = 0; k < row.size(); ++k) {
            if (k < 2) {
                auto it = idMap.find(row[k]);
                if (it != idMap.end()) buffer += it->second;
                else buffer += std::to_string(row[k]);
            }
            else {
                buffer += std::to_string(row[k]);
            }

            if (k + 1 < row.size()) buffer += ',';
        }
        buffer += '\n';

        if (buffer.size() >= flushThreshold) {
            out.write(buffer.data(), buffer.size());
            buffer.clear();
        }
    }

    if (!buffer.empty()) {
        out.write(buffer.data(), buffer.size());
    }

    return true;
}

/**
 * Summary:
 *    Compares each row of an encoded integer matrix with every subsequent row,
 *    checking column-by-column differences (ignoring column 0). If the number
 *    of differing columns is less than or equal to the threshold X, the
 *    function records a result entry consisting of:
 *       - row i, column 0 value
 *       - row j, column 0 value
 *       - the total number of differing columns
 *       - the list of column indices where differences occurred
 *
 * Remarks:
 *    Only row pairs (i, j) with j > i are evaluated. The comparison checks
 *    exactly 32 columns (1 through 32), since column 0 is ignored.
 *
 * Params:
 *    matrix      - The integer-encoded matrix (row-major).
 *    maxDifferences - Threshold for the maximum allowed number of differing columns.
 *
 * Return:
 *    A vector of results, where each entry contains:
 *        [ value_i_col0,
 *          value_j_col0,
 *          differenceCount,
 *          list of differing column indices ]
 */
std::vector<std::vector<int>> compareRowsSingleThread(
    const std::vector<std::vector<int>>& matrix,
    int maxDifferences,
    std::vector<std::unordered_map<int, std::string>> intToStringMaps)
{
    std::vector<std::vector<int>> results;

    if (matrix.empty() || matrix[0].size() < 33) {
        return results;
    }

    std::cout << std::endl << "Running comparison using one thread..." << std::endl;

    const size_t numRows = matrix.size();
    const size_t numCols = 33;  // per your fixed schema

    for (size_t i = 0; i < numRows; ++i) {
        for (size_t j = i + 1; j < numRows; ++j) {

            int diffCount = 0;
            std::vector<int> diffIndices;
            diffIndices.reserve(maxDifferences + 1);

            // Compare columns 1 through 32
            for (size_t col = 1; col < numCols; ++col) {

                if (matrix[i][col] != matrix[j][col]) {
                    diffCount++;
                    diffIndices.push_back(static_cast<int>(col));

                    // Early exit if exceeding threshold
                    if (diffCount > maxDifferences) {
                        break;
                    }
                }
            }

            if (diffCount <= maxDifferences) {
                std::vector<int> entry;
                entry.reserve(3 + diffIndices.size());

                entry.push_back(matrix[i][0]);     // id of ith record
                entry.push_back(matrix[j][0]);     // id of jth record
                entry.push_back(diffCount);        // number of differences

                // Append all differing column indices
                entry.insert(entry.end(), diffIndices.begin(), diffIndices.end());

                results.push_back(std::move(entry));
            }
        }
    }

    return results;
}

/**
 * Summary:
 *    Performs pairwise row comparisons using a strided thread‑distribution model.
 *    Each thread processes every Nth row (where N is the total thread count),
 *    compares its assigned rows against all subsequent rows, and records column
 *    positions where values differ up to a specified limit. Thread‑local results
 *    are merged into a shared global results buffer under mutex protection.
 *
 * Params:
 *    matrix          - 2D vector representing the dataset to compare. Column 0 holds
 *                      row identifiers; remaining columns contain comparable values.
 *    maxDifferences  - Maximum allowed number of differing columns for a pair to be
 *                      recorded.
 *    threadId        - Unique index of the current worker thread.
 *    numThreads      - Total number of worker threads participating in the work.
 *    globalResults   - Shared output vector receiving all row‑pair comparison results.
 *    resultsMutex    - Mutex used to synchronize writes to globalResults.
 *
 * Return:
 *    None. Valid comparison results are appended to globalResults.
 */
static void comparePortion(
    const std::vector<std::vector<int>>& matrix,
    int maxDifferences,
    int threadId,
    int numThreads,
    std::vector<std::vector<int>>& globalResults,
    std::mutex& resultsMutex)
{
    const size_t numRows = matrix.size();
    const size_t numCols = 33;

    std::vector<std::vector<int>> localBuf;
    localBuf.reserve(4096);

    for (size_t i = 0 + threadId; i < numRows; i = i + numThreads) {
        for (size_t j = i + 1; j < numRows; ++j) {

            int diffCount = 0;
            std::vector<int> diffIndices;
            diffIndices.reserve(maxDifferences + 1);

            for (size_t col = 1; col < numCols; ++col) {
                if (matrix[i][col] != matrix[j][col]) {
                    diffCount++;
                    diffIndices.push_back(static_cast<int>(col));
                    if (diffCount > maxDifferences) {
                        break;
                    }
                }
            }

            if (diffCount <= maxDifferences) {
                std::vector<int> entry;
                entry.reserve(3 + diffIndices.size());
                entry.push_back(matrix[i][0]);
                entry.push_back(matrix[j][0]);
                entry.push_back(diffCount);
                entry.insert(entry.end(), diffIndices.begin(), diffIndices.end());
                localBuf.push_back(std::move(entry));
            }
        }
    }

    if (!localBuf.empty()) {
        std::lock_guard<std::mutex> lock(resultsMutex);
        globalResults.insert(globalResults.end(),
            std::make_move_iterator(localBuf.begin()),
            std::make_move_iterator(localBuf.end()));
        localBuf.clear();
        localBuf.shrink_to_fit();
    }
    std::lock_guard<std::mutex> lock(resultsMutex);
    std::cout << "Thread ID " << threadId << " has finished." << std::endl;
}

/**
 * Summary:
 *    Launches a multi‑threaded row‑comparison workflow. The function partitions
 *    the input matrix into contiguous row ranges, assigns each range to a worker
 *    thread, and uses compareChunk to detect row‑pair differences up to a
 *    specified limit. All thread‑generated results are merged into a shared
 *    results vector with mutex protection.
 *
 * Params:
 *    matrix          - 2D vector representing the dataset to compare. Column 0
 *                      contains row identifiers; remaining columns contain values
 *                      used for comparison.
 *    maxDifferences  - Maximum number of differing columns allowed for a row pair
 *                      to be included in the results.
 *
 * Return:
 *    A vector of result entries, where each entry contains:
 *       [rowIdA, rowIdB, differenceCount, diffIndex1, diffIndex2, ...]
 *    representing all row pairs whose differences do not exceed the specified
 *    threshold.
 */
std::vector<std::vector<int>> compareRowsMultipleThread(
    const std::vector<std::vector<int>>& matrix,
    int maxDifferences,
    std::vector<std::unordered_map<int, std::string>> intToStringMaps)
{
    if (matrix.empty() || matrix[0].size() < 33) {
        return {};
    }

    std::cout << std::endl << "Running comparison using multiple threads..." << std::endl;

    const size_t numRows = matrix.size();
    unsigned int threadCount = std::thread::hardware_concurrency();
    //unsigned int threadCount = 8;
    if (threadCount == 0) {
        threadCount = 4;
    }

    std::vector<std::thread> threads;
    threads.reserve(threadCount);

    std::vector<std::vector<int>> results;
    results.reserve(1024);

    std::mutex resultsMutex;

    for (unsigned int t = 0; t < threadCount; ++t) {

        threads.emplace_back(
            comparePortion,
            std::cref(matrix),
            maxDifferences,
            t,
            threadCount,
            std::ref(results),
            std::ref(resultsMutex)
        );
    }

    for (auto& th : threads) {
        th.join();
    }

    return results;
}

/**
 * Summary:
 *    Converts a 2D matrix of integers into two flat arrays: one containing the
 *    row identifiers (from column 0) and another containing the remaining column
 *    values in row‑major order. This layout is convenient for GPU processing or
 *    other performance‑oriented workflows requiring contiguous memory.
 *
 * Params:
 *    matrix               - Input 2D vector where each row's first element is an ID
 *                           and remaining elements are attribute values.
 *    idArray              - Output pointer receiving a newly allocated array of row IDs.
 *    flatArray            - Output pointer receiving a newly allocated flat attribute array.
 *    numRows              - Total number of rows to process.
 *    numColsWithoutFirst  - Number of attribute columns per row (excluding the first ID column).
 *
 * Return:
 *    None. idArray and flatArray are allocated and populated by the function.
 */
void flattenMatrix(
    const std::vector<std::vector<int>>& matrix,
    int*& idArray,
    int*& flatArray,
    const int& numRows,
    const int& numColsWithoutFirst)
{
    if (numRows == 0) {
        idArray = nullptr;
        flatArray = nullptr;
        return;
    }

    int countFlat = numRows * numColsWithoutFirst;

    idArray = new int[numRows];
    flatArray = new int[countFlat];

    for (int r = 0; r < numRows; ++r) {
        idArray[r] = matrix[r][0];

        const int* src = matrix[r].data() + 1;
        int* dst = flatArray + r * numColsWithoutFirst;

        for (int c = 0; c < numColsWithoutFirst; ++c) {
            dst[c] = src[c];
        }
    }
}

/**
 * Summary:
 *    Executes a GPU‑accelerated pairwise row comparison on the input matrix.
 *    The function flattens the dataset, transfers it to the GPU, invokes a CUDA
 *    kernel to detect row differences up to a specified threshold, retrieves the
 *    results back to the host, and formats them into a vector‑of‑vectors output.
 *    All GPU memory is allocated, managed, and released within this function.
 *
 * Params:
 *    matrix          - 2D vector representing the dataset to compare. Column 0
 *                      contains row identifiers; columns 1–32 contain comparable
 *                      attributes.
 *    maxDifferences  - Maximum number of differing columns allowed for a pair to
 *                      be included in the results.
 *
 * Return:
 *    A vector of result rows. Each result row has the structure:
 *       [rowIdA, rowIdB, differenceCount, diffIndex1, diffIndex2, ...]
 *    representing all row pairs whose difference count is less than or equal to
 *    maxDifferences.
 */
std::vector<std::vector<int>> compareRowsGPU(
    const std::vector<std::vector<int>>& matrix,
    int maxDifferences,
    std::vector<std::unordered_map<int, std::string>> intToStringMaps)
{
    if (matrix.empty() || matrix[0].size() < 33) {
        return {};
    }
    std::cout << std::endl << "Running comparison in GPU..." << std::endl;

    // declare host variables
    int* h_materialData = nullptr, * h_materialList = nullptr, * h_differenceResults = nullptr;
    int h_maxDifferences, h_differenceIndex, h_quantityOfMaterials;

    // initialize host variables
    h_quantityOfMaterials = (int)matrix.size();
    h_maxDifferences = maxDifferences;
    h_differenceIndex = 0;

    // declare device variables
    int* d_materialData, * d_materialList, * d_differenceResults;
    int* d_differenceIndex;

    // flatten the matrix and extract the list of materials
    flattenMatrix(matrix, h_materialList, h_materialData, h_quantityOfMaterials, 32);

    // copy variables to Device
    CUDA_CHECK(cudaMalloc(&d_differenceIndex, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_differenceIndex, &h_differenceIndex, sizeof(int), cudaMemcpyHostToDevice));

    // copy arrays to Device
    CUDA_CHECK(cudaMalloc(&d_materialData, sizeof(int) * h_quantityOfMaterials * 32));
    CUDA_CHECK(cudaMemcpy(d_materialData, h_materialData, sizeof(int) * h_quantityOfMaterials * 32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_materialList, sizeof(int) * h_quantityOfMaterials));
    CUDA_CHECK(cudaMemcpy(d_materialList, h_materialList, sizeof(int) * h_quantityOfMaterials, cudaMemcpyHostToDevice));
    size_t bytes = 3ULL * 1024 * 1024 * 1024; // 3 GB
    CUDA_CHECK(cudaMalloc(&d_differenceResults, bytes));
    CUDA_CHECK(cudaMemset(d_differenceResults, 0xFF, bytes));

    // determine kernel launch parameters
    const int THREADS_PER_BLOCK = 512;
    long long totalThreads = h_quantityOfMaterials;
    long long blocks = (totalThreads + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    // determine the amount of results that can be stored in the allocated memory
    int resultSize = 3 + maxDifferences;
    int maxStorableResults = bytes / (resultSize * sizeof(int));

    // launch kernel
    auto start = std::chrono::high_resolution_clock::now();
    compareRowsCuda << <blocks, THREADS_PER_BLOCK >> > (d_materialData, d_materialList, d_differenceResults, h_quantityOfMaterials, h_maxDifferences, d_differenceIndex, maxStorableResults);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    std::cout << "Kernel execution time: " << duration / 1000.0 << " s" << std::endl;

    // copy data to Host
    CUDA_CHECK(cudaMemcpy(&h_differenceIndex, d_differenceIndex, sizeof(int), cudaMemcpyDeviceToHost));
    int quantityOfResults = h_differenceIndex * resultSize;
    int quantityOfBytes = quantityOfResults * sizeof(int);
    std::cout << "Bytes to be transferred from GPU: " << quantityOfBytes << std::endl;
    h_differenceResults = (int*)malloc(sizeof(int) * quantityOfResults);
    CUDA_CHECK(cudaMemcpy(h_differenceResults, d_differenceResults, sizeof(int) * quantityOfResults, cudaMemcpyDeviceToHost));

    // Wrap results into a vector of vector of integer
    std::vector<std::vector<int>> differenceResults;
    differenceResults.resize(h_differenceIndex);
    for (int i = 0; i < h_differenceIndex; i++) {
        differenceResults[i].assign(h_differenceResults + i * resultSize, h_differenceResults + (i + 1) * resultSize
        );
    }

    // free CPU memory
    delete[] h_materialData;
    delete[] h_materialList;
    free(h_differenceResults);

    // free GPU memory
    CUDA_CHECK(cudaFree(d_materialData));
    CUDA_CHECK(cudaFree(d_materialList));
    CUDA_CHECK(cudaFree(d_differenceResults));
    CUDA_CHECK(cudaFree(d_differenceIndex));

    // return results
    return differenceResults;
}

int main() {
    // Initialize variables
	std::string path = "C:\\Users\\cbq\\"; // Adjust path as needed
    std::vector<std::string> header;
    std::vector<std::vector<std::string>> data;
    std::vector<std::unordered_map<std::string, int>> stringToIntMaps;
    std::vector<std::unordered_map<int, std::string>> intToStringMaps;
    int maxDifferences = 4;

    int numColumns = 32;
    int numRows = 200000;
    std::vector<int> uniquesPerColumn = { 2, 3, 3, 2, 3, 3, 2, 3, 2, 2, 2, 3, 3, 3, 2, 3, 2, 3, 3, 3, 2, 3, 2, 3, 2, 2, 2, 1, 1, 2, 3, 3 };
    std::vector<double> skewPerColumn = { 0.37856, 0.387766, 0.5, 0, 0, 0.753992, 0.5, 0, 0.070659, 0.002398, 0.384633, 0.374765, 0.345633, 0.749849, 0.035461, 0.016214, 0, 0.174782, 0.556583, 0, 0.491368, 0.371546, 0, 0.620911, 0, 0, 0.657563, 0, 0, 0.794668, 0.56765, 0 };

    std::vector<std::vector<std::string>> syntheticData = MEASURE_EXECUTION(generateSyntheticTextData, numRows, numColumns, uniquesPerColumn, skewPerColumn);
    header = std::move(syntheticData.front());
    syntheticData.erase(syntheticData.begin());
    data = std::move(syntheticData);
    bool cleanResult = cleanVector(syntheticData);

    /*
    // Read the data file to compare
    bool status = MEASURE_EXECUTION(readCSV, path & "yourdata.csv", header, data);
    if (!status) {
        std::cout << "Failed to read CSV." << std::endl;
        return 1;
    }
    */

    // Process data so that the matrix is only composed of integers
    std::vector<std::vector<std::string>> transposedData = MEASURE_EXECUTION(transposeMatrix<std::string>, data);
    std::vector<std::vector<int>> encodedMatrix = MEASURE_EXECUTION(encodeTransposedData, transposedData, stringToIntMaps, intToStringMaps);
    std::vector<std::vector<int>> transposedEncodedMatrix = MEASURE_EXECUTION(transposeMatrix<int>, encodedMatrix);

    // Clear memory from intermediate vectors as we now have all the necessary components to get them back later if needed
    cleanResult = MEASURE_EXECUTION(cleanVector<std::string>, data);
    cleanResult = MEASURE_EXECUTION(cleanVector<std::string>, transposedData);
    cleanResult = MEASURE_EXECUTION(cleanVector<int>, encodedMatrix);

    // Define vectors for result storage
    std::vector<std::vector<int>> comparisonResults;
    bool result;

    // Call the multiple implementations to compare their performance
    comparisonResults = MEASURE_EXECUTION(compareRowsSingleThread, transposedEncodedMatrix, maxDifferences, intToStringMaps);
    std::cout << "Number of material pairs with " << maxDifferences << " differences or less: " << comparisonResults.size() << std::endl;
    result = MEASURE_EXECUTION(translateAndWriteCsv, comparisonResults, intToStringMaps, path + "SingleThreadResults.csv", 1 << 20);
    cleanResult = MEASURE_EXECUTION(cleanVector<int>, comparisonResults);

    comparisonResults = MEASURE_EXECUTION(compareRowsMultipleThread, transposedEncodedMatrix, maxDifferences, intToStringMaps);
    std::cout << "Number of material pairs with " << maxDifferences << " differences or less: " << comparisonResults.size() << std::endl;
    result = MEASURE_EXECUTION(translateAndWriteCsv, comparisonResults, intToStringMaps, path + "MultiThreadResults.csv", 1 << 20);
    cleanResult = MEASURE_EXECUTION(cleanVector<int>, comparisonResults);

    comparisonResults = MEASURE_EXECUTION(compareRowsGPU, transposedEncodedMatrix, maxDifferences, intToStringMaps);
    std::cout << "Number of material pairs with " << maxDifferences << " differences or less: " << comparisonResults.size() << std::endl;
    result = MEASURE_EXECUTION(translateAndWriteCsv, comparisonResults, intToStringMaps, path + "GPUResults.csv", 1 << 20);

    cleanResult = MEASURE_EXECUTION(cleanVector<int>, transposedEncodedMatrix);
    cleanResult = MEASURE_EXECUTION(cleanVector<int>, comparisonResults);

    // Stop
    return 0;
}