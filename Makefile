# macOS (Apple clang + GLUT/OpenGL 프레임워크)
CXX      = clang++
CXXFLAGS = -std=c++17 -O2 -Wall
LDFLAGS  = -framework GLUT -framework OpenGL

interactive_rt: src/interactive_glut.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

run: interactive_rt
	./interactive_rt

clean:
	rm -f interactive_rt
