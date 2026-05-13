CXX      = g++
CXXFLAGS = -std=c++17 -O2 -Wall -Wextra
TARGET   = dqn_cartpole

all: $(TARGET)

$(TARGET): main.cpp neural_net.h cartpole.h replay_buffer.h
	$(CXX) $(CXXFLAGS) -o $(TARGET) main.cpp

clean:
	rm -f $(TARGET)
