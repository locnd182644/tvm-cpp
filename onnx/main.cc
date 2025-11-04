#include <iostream>
#include <fstream>
#include <iostream>
#include <optional>
#include <tvm/ffi/c_api.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/object.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/container/shape.h>
#include <tvm/runtime/vm/vm.h>
#include <algorithm> // Add this at the top with other includes
#include <chrono>

using namespace std;
using namespace std::chrono;

std::vector<float> load_bin(const char* path, size_t expected_elems) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error(std::string("Cannot open ") + path);
    }
    in.seekg(0, std::ios::end);
    size_t bytes = in.tellg();
    in.seekg(0, std::ios::beg);
    if (bytes != expected_elems * sizeof(float)) {
        std::cerr << "Warning: expected " << expected_elems*sizeof(float) << " bytes, got " << bytes << " bytes\n";
    }
    std::vector<float> v(expected_elems);
    in.read(reinterpret_cast<char*>(v.data()), std::min(bytes, expected_elems*sizeof(float)));
    return v;
}

struct CPUNDAlloc
{
  void AllocData(DLTensor *tensor)
  {
    tensor->data = malloc(tvm::ffi::GetDataSize(*tensor));
  }
  void FreeData(DLTensor *tensor) { free(tensor->data); }
};

// const char* labels[] = {"plane",
//                         "car",
//                         "bird",
//                         "cat",
//                         "deer",
//                         "dog",
//                         "frog",
//                         "horse",
//                         "ship",
//                         "truck"
//                     };

// const int shapes[] = {1, 3, 32, 32};

const char* labels[] = {
    "Foreign material",
    "Over etching",
    "Residue",
    "Resin",
    "Size not enough",
    "UnProcessed"
};

const int shapes[] = {1, 96, 96, 3};

#define LABELS_COUNT (sizeof(labels) / sizeof(labels[0]))

int main(int argc, char** argv)
{
    std::cout << "--- TVM C++ ONNX Example ---" << std::endl;
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <input_image.bin>" << std::endl;
        return 1;
    }

    std::string path = "./libtvm_model.so";

    // Load the shared object
    tvm::ffi::Module m = tvm::ffi::Module::LoadFromFile(path);

    tvm::ffi::Optional<tvm::ffi::Function> vm_load_executable = m->GetFunction("vm_load_executable");
    CHECK(vm_load_executable != nullptr)
        << "Error: `vm_load_executable` does not exist in file `" << path << "`";
    std::cout << "Found vm_load_executable()" << std::endl;

    // Create a VM from the Executable
    tvm::ffi::Module mod = (*vm_load_executable)().cast<tvm::ffi::Module>();
    tvm::ffi::Optional<tvm::ffi::Function> vm_initialization = mod->GetFunction("vm_initialization");
    if (!vm_initialization.has_value()) {
        LOG(FATAL) << "Error: `vm_initialization` does not exist in file `" << path << "`";
    } 
    std::cout << "Found vm_initialization()" << std::endl;

    // Initialize the VM
    tvm::Device device{kDLCPU, 0};
    (*vm_initialization)(static_cast<int>(device.device_type), static_cast<int>(device.device_id),
                        static_cast<int>(tvm::runtime::memory::AllocatorType::kPooled), static_cast<int>(kDLCPU), 0,
                        static_cast<int>(tvm::runtime::memory::AllocatorType::kPooled));
    std::cout << "vm initialized" << std::endl;

    tvm::ffi::Optional<tvm::ffi::Function> main = mod->GetFunction("main");
    CHECK(main != nullptr)
        << "Error: Entry function does not exist in file `" << path << "`";
    std::cout << "Found main()" << std::endl;

    // Load binary data
    auto input_img = load_bin(argv[1], shapes[0] * shapes[1] * shapes[2] * shapes[3]);

    std::vector<float> C(LABELS_COUNT, 0.0f);

    // Create and initialize the input array
    tvm::ffi::Tensor IMG = tvm::ffi::Tensor::FromNDAlloc(CPUNDAlloc(), {shapes[0], shapes[1], shapes[2], shapes[3]}, {kDLFloat, 32, 1}, device);

    memcpy(IMG.data_ptr(), input_img.data(), sizeof(float) * input_img.size());

    // Measure Take Time
    // Get starting timepoint
    auto start = high_resolution_clock::now();
    // Run the main function
    tvm::ffi::Tensor output = (*main)(IMG).cast<tvm::ffi::Tensor>();
    // Get ending timepoint
    auto stop = high_resolution_clock::now();
    auto duration = duration_cast<microseconds>(stop - start);

    cout << "Time taken by function: "
         << duration.count() << " microseconds" << endl;

    memcpy(C.data(), output.data_ptr(), sizeof(float) * C.size());

    printf("Output C:\n");
    for (int i = 0; i < LABELS_COUNT; ++i) 
    {
        std::cout << C[i] << " ";
    }
    std::cout << std::endl;

    // Find max element and its index
    auto max_iter = std::max_element(C.begin(), C.end());
    int max_index = std::distance(C.begin(), max_iter);
    float max_value = *max_iter;
    std::cout << "Max value: " << max_value << " at index: " << max_index << std::endl;
    std::cout << "Predicted label: " << labels[max_index] << std::endl;
    
    return 0;
}