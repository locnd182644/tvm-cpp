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

const char* labels[] = {"T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"};  

int main()
{
    std::cout << "--- TVM C++ MNIST Example ---" << std::endl;

    std::string path = "./linear_relu_mnist.so";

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
    auto w0 = load_bin("weights/w0.bin", 128 * 784);
    auto b0 = load_bin("weights/b0.bin", 128);
    auto w1 = load_bin("weights/w1.bin", 128 * 10);
    auto b1 = load_bin("weights/b1.bin", 10);
    auto input_img = load_bin("weights/input_img.bin", 784);

    std::vector<float> C(10, 0.0f);

    // Create and initialize the input array
    tvm::ffi::Tensor IMG = tvm::ffi::Tensor::FromNDAlloc(CPUNDAlloc(), {1, 784}, {kDLFloat, 32, 1}, device);
    tvm::ffi::Tensor W0 = tvm::ffi::Tensor::FromNDAlloc(CPUNDAlloc(), {128, 784}, {kDLFloat, 32, 1}, device);
    tvm::ffi::Tensor B0 = tvm::ffi::Tensor::FromNDAlloc(CPUNDAlloc(), {128}, {kDLFloat, 32, 1}, device);
    tvm::ffi::Tensor W1 = tvm::ffi::Tensor::FromNDAlloc(CPUNDAlloc(), {10, 128}, {kDLFloat, 32, 1}, device);
    tvm::ffi::Tensor B1 = tvm::ffi::Tensor::FromNDAlloc(CPUNDAlloc(), {10}, {kDLFloat, 32, 1}, device);

    memcpy(IMG->data, input_img.data(), sizeof(float) * input_img.size());
    memcpy(W0->data, w0.data(), sizeof(float) * w0.size());
    memcpy(B0->data, b0.data(), sizeof(float) * b0.size());
    memcpy(W1->data, w1.data(), sizeof(float) * w1.size());
    memcpy(B1->data, b1.data(), sizeof(float) * b1.size());

    std::cout << "Input array initialized" << std::endl;
    
    // Run the main function
    tvm::ffi::Tensor output = (*main)(IMG, W0, B0, W1, B1).cast<tvm::ffi::Tensor>();

    memcpy(C.data(), output->data, sizeof(float) * C.size());

    printf("Output C:\n");
    for (int i = 0; i < 10; ++i) {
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