cd /opt/llama.cpp
./build/bin/llama-completion \
    -m /opt/arden/gguf/arden-280m-f16.gguf \
    -p "My name is" \
    -n 50 --temp 0.7


    ./build/bin/llama-completion \
    -m /opt/arden/gguf/arden-280m-f16.gguf \
    -p "Who created Arden?" \
    -n 50 --temp 0.7


    ./build/bin/llama-completion \
    -m /opt/arden/gguf/arden-280m-f16.gguf \
    -p "Arden was created by" \
    -n 50 --temp 0.7