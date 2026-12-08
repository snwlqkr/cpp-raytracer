#define GL_SILENCE_DEPRECATION
#include <GLUT/glut.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <thread>
#include <algorithm>
#include <string>
#include <cstdint>

const double INF = 1e9;
const double PI = 3.1415926535897932385;

// =========================================================
// [전역 상태 변수]
// =========================================================
const int W = 640; 
const int H = 360;
int last_time = 0;
int num_threads = 4;
bool use_aa = true; // 안티앨리어싱 기본 활성화

// =========================================================
// [기저 수학] Vector3
// =========================================================
struct Vec3 {
    double x, y, z;
    Vec3() : x(0), y(0), z(0) {}
    Vec3(double x, double y, double z) : x(x), y(y), z(z) {}
    Vec3 operator+(const Vec3& v) const { return {x+v.x, y+v.y, z+v.z}; }
    Vec3 operator-(const Vec3& v) const { return {x-v.x, y-v.y, z-v.z}; }
    Vec3 operator*(const Vec3& v) const { return {x*v.x, y*v.y, z*v.z}; }
    Vec3 operator*(double t) const { return {x*t, y*t, z*t}; }
    Vec3 operator/(double t) const { return {x/t, y/t, z/t}; }
    Vec3& operator+=(const Vec3& v) { x+=v.x; y+=v.y; z+=v.z; return *this; }
    double length() const { return std::sqrt(x*x + y*y + z*z); }
    Vec3 normalize() const { double n = length(); return n > 1e-12 ? *this / n : *this; }
};

inline Vec3 operator*(double t, const Vec3& v) { return v * t; }
inline double dot(const Vec3& u, const Vec3& v) { return u.x*v.x + u.y*v.y + u.z*v.z; }
inline Vec3 cross(const Vec3& u, const Vec3& v) { return {u.y*v.z - u.z*v.y, u.z*v.x - u.x*v.z, u.x*v.y - u.y*v.x}; }
Vec3 reflect(const Vec3& d, const Vec3& n) { return d - n * 2.0 * dot(d, n); }

bool refract(const Vec3& d, const Vec3& n, double eta, Vec3& refracted) {
    double cos_i = -dot(d, n);
    double sin2_t = eta * eta * (1.0 - cos_i * cos_i);
    if (sin2_t > 1.0) return false;
    double cos_t = std::sqrt(1.0 - sin2_t);
    refracted = d * eta + n * (eta * cos_i - cos_t);
    return true;
}

struct Ray {
    Vec3 origin, dir;
    Ray(Vec3 o, Vec3 d) : origin(o), dir(d.normalize()) {}
};

// =========================================================
// [기하학 및 씬 구성]
// =========================================================
enum class ShapeType { SPHERE, PLANE };
enum class MatType { DIFFUSE, MIRROR, GLASS, CHECKER };

struct Object {
    ShapeType shape; MatType mat;
    Vec3 pos; Vec3 normal; double radius;
    Vec3 color; double ior;

    Object(ShapeType s, MatType m, Vec3 p, double r, Vec3 c, double i) 
        : shape(s), mat(m), pos(p), normal(Vec3(0,0,0)), radius(r), color(c), ior(i) {}
    Object(ShapeType s, MatType m, Vec3 p, Vec3 n, Vec3 c) 
        : shape(s), mat(m), pos(p), normal(n), radius(0), color(c), ior(0) {}
};

double hit_sphere(const Object& obj, const Ray& r, Vec3& out_n) {
    Vec3 oc = r.origin - obj.pos;
    double b = dot(oc, r.dir), c = dot(oc, oc) - obj.radius * obj.radius;
    double disc = b*b - c;
    if (disc < 0) return -1.0;
    double sq = std::sqrt(disc), t1 = -b - sq, t2 = -b + sq;
    double t = (t1 > 1e-4) ? t1 : ((t2 > 1e-4) ? t2 : -1.0);
    if (t > 0) out_n = (r.origin + r.dir * t - obj.pos).normalize();
    return t;
}

double hit_plane(const Object& obj, const Ray& r, Vec3& out_n) {
    double denom = dot(obj.normal, r.dir);
    if (std::abs(denom) < 1e-8) return -1.0;
    double t = dot(obj.pos - r.origin, obj.normal) / denom;
    if (t > 1e-4) { out_n = obj.normal; return t; }
    return -1.0;
}

struct Scene {
    std::vector<Object> objects;
    Vec3 light_pos = {0.0, 6.0, 2.0};
};
Scene scene;
std::vector<uint8_t> pixel_buffer(W * H * 3, 0);

// =========================================================
// [광선 추적 코어] 
// =========================================================
Vec3 trace(const Ray& r, const Scene& scene, int depth = 0) {
    if (depth > 4) return {0,0,0}; 

    double t_min = INF; const Object* hit_obj = nullptr; Vec3 hit_n;
    
    for(const auto& obj : scene.objects) {
        Vec3 temp_n; double t = -1.0;
        if(obj.shape == ShapeType::SPHERE) t = hit_sphere(obj, r, temp_n);
        else if(obj.shape == ShapeType::PLANE) t = hit_plane(obj, r, temp_n);
        
        if(t > 1e-4 && t < t_min) { t_min = t; hit_obj = &obj; hit_n = temp_n; }
    }

    if(!hit_obj) {
        double ty = 0.5 * (r.dir.y + 1.0);
        return Vec3(1.0, 1.0, 1.0)*(1.0 - ty) + Vec3(0.5, 0.7, 1.0)*ty; 
    }

    Vec3 p = r.origin + r.dir * t_min, n = hit_n;
    bool outside = dot(r.dir, n) < 0;
    if(!outside) n = n * -1.0; 

    Vec3 base_color = hit_obj->color;
    if(hit_obj->mat == MatType::CHECKER) {
        int ix = std::floor(p.x * 2.0), iz = std::floor(p.z * 2.0);
        base_color = ((ix + iz) % 2 == 0) ? Vec3(0.9, 0.9, 0.9) : Vec3(0.2, 0.2, 0.2);
    }

    if(hit_obj->mat == MatType::MIRROR) {
        return base_color * trace(Ray(p + n*1e-4, reflect(r.dir, n)), scene, depth+1);
    }
    
    if(hit_obj->mat == MatType::GLASS) {
        double ior = hit_obj->ior, eta = outside ? (1.0 / ior) : ior;
        double cos_theta = std::abs(dot(r.dir, n));
        double r0 = std::pow((1.0 - ior)/(1.0 + ior), 2);
        double kr = r0 + (1.0 - r0)*std::pow(1.0 - cos_theta, 5);
        
        Vec3 refl_color = trace(Ray(p + n*1e-4, reflect(r.dir, n)), scene, depth+1);
        Vec3 refr_dir;
        if(refract(r.dir, n, eta, refr_dir)) {
            Vec3 refr_color = trace(Ray(p - n*1e-4, refr_dir), scene, depth+1);
            return base_color * (refl_color * kr + refr_color * (1.0 - kr));
        }
        return base_color * refl_color;
    }

    Vec3 to_light = scene.light_pos - p;
    double dist_to_light = to_light.length();
    Vec3 ldir = to_light / dist_to_light;

    bool in_shadow = false;
    for(const auto& o : scene.objects) {
        Vec3 tn; double st = -1.0;
        if(o.shape == ShapeType::SPHERE) st = hit_sphere(o, Ray(p+n*1e-4, ldir), tn);
        else if(o.shape == ShapeType::PLANE) st = hit_plane(o, Ray(p+n*1e-4, ldir), tn);
        if(st > 1e-4 && st < dist_to_light) { in_shadow = true; break; }
    }

    double diff = std::max(dot(n, ldir), 0.0);
    Vec3 ambient = base_color * 0.15;
    Vec3 diffuse = in_shadow ? Vec3(0,0,0) : base_color * diff * 0.85;
    
    Vec3 half_dir = (ldir + (r.dir * -1.0)).normalize();
    double spec = std::pow(std::max(dot(n, half_dir), 0.0), 64.0);
    Vec3 specular = in_shadow ? Vec3(0,0,0) : Vec3(1,1,1) * spec * 0.4;

    return ambient + diffuse + specular;
}

// =========================================================
// [카메라 클래스 (키보드 전용)]
// =========================================================
class Camera {
public:
    Vec3 pos, front, right, up;
    double yaw, pitch;
    bool keys[256] = {false};
    bool special_keys[256] = {false};

    Camera(Vec3 start_pos) : pos(start_pos), yaw(-PI/2.0), pitch(0.0) { update_vectors(); }

    void update_vectors() {
        front.x = std::cos(yaw) * std::cos(pitch);
        front.y = std::sin(pitch);
        front.z = std::sin(yaw) * std::cos(pitch);
        front = front.normalize();
        right = cross(front, Vec3(0,1,0)).normalize();
        up = cross(right, front).normalize();
    }

    void move(double delta_time) {
        double speed = 3.0 * delta_time;
        double rot_speed = 1.5 * delta_time; 

        // 위치 이동 (W, A, S, D, Q, E)
        if (keys['w'] || keys['W']) pos = pos + front * speed;
        if (keys['s'] || keys['S']) pos = pos - front * speed;
        if (keys['a'] || keys['A']) pos = pos - right * speed;
        if (keys['d'] || keys['D']) pos = pos + right * speed;
        if (keys['e'] || keys['E']) pos = pos + Vec3(0,1,0) * speed;
        if (keys['q'] || keys['Q']) pos = pos - Vec3(0,1,0) * speed;
        
        // 360도 시점 회전 (방향키)
        if (special_keys[GLUT_KEY_LEFT])  yaw -= rot_speed;
        if (special_keys[GLUT_KEY_RIGHT]) yaw += rot_speed;
        if (special_keys[GLUT_KEY_UP])    pitch += rot_speed;
        if (special_keys[GLUT_KEY_DOWN])  pitch -= rot_speed;
        
        pitch = std::clamp(pitch, -PI/2.0 + 0.1, PI/2.0 - 0.1);
        update_vectors();
    }
};
Camera cam(Vec3(0, 0.8, 2.5));

// =========================================================
// 멀티스레드 기반 렌더링 + [2x2 박스 필터 AA]
// =========================================================
void render_chunk(int start_y, int end_y, int width, int height) 
{
    double aspect = (double)width / height;
    double half_h = std::tan(45.0 * PI / 360.0);
    double half_w = aspect * half_h;

    for (int j = start_y; j < end_y; ++j) {
        for (int i = 0; i < width; ++i) {
            Vec3 color(0,0,0);

            if (use_aa) {
                double offsets[2] = {0.25, 0.75};
                for (double sj : offsets) {
                    for (double si : offsets) {
                        double u = (2.0 * (i + si) / width - 1.0) * half_w;
                        double v = (2.0 * (j + sj) / height - 1.0) * half_h; 
                        Ray ray(cam.pos, cam.front + cam.right * u + cam.up * v);
                        color += trace(ray, scene);
                    }
                }
                color = color / 4.0; 
            } 
            else {
                double u = (2.0 * (i + 0.5) / width - 1.0) * half_w;
                double v = (2.0 * (j + 0.5) / height - 1.0) * half_h; 
                Ray ray(cam.pos, cam.front + cam.right * u + cam.up * v);
                color = trace(ray, scene);
            }

            color.x = std::pow(std::clamp(color.x, 0.0, 1.0), 1.0/2.2);
            color.y = std::pow(std::clamp(color.y, 0.0, 1.0), 1.0/2.2);
            color.z = std::pow(std::clamp(color.z, 0.0, 1.0), 1.0/2.2);

            int idx = (j * width + i) * 3;
            pixel_buffer[idx + 0] = (uint8_t)(color.x * 255.0);
            pixel_buffer[idx + 1] = (uint8_t)(color.y * 255.0);
            pixel_buffer[idx + 2] = (uint8_t)(color.z * 255.0);
        }
    }
}

// =========================================================
// [GLUT 콜백 및 메인 루프]
// =========================================================
void display() {
    int current_time = glutGet(GLUT_ELAPSED_TIME);
    double delta_time = (current_time - last_time) / 1000.0;
    last_time = current_time;
    if (delta_time <= 0.0) delta_time = 0.016;

    cam.move(delta_time);

    std::vector<std::thread> threads;
    int chunk_size = H / num_threads;
    int rem = H % num_threads;
    int current_y = 0;
    
    for (int i = 0; i < num_threads; ++i) {
        int start_y = current_y;
        int end_y = start_y + chunk_size + (i < rem ? 1 : 0);
        current_y = end_y;
        threads.emplace_back(render_chunk, start_y, end_y, W, H);
    }
    for (auto& t : threads) t.join(); 

    glClear(GL_COLOR_BUFFER_BIT);
    glDrawPixels(W, H, GL_RGB, GL_UNSIGNED_BYTE, pixel_buffer.data());
    glutSwapBuffers();

    std::string title = "Real-time C++ Raytracer | FPS: " + std::to_string((int)(1.0 / delta_time)) 
                        + " | AA: " + (use_aa ? "ON (Box Filter)" : "OFF (Press 'F')");
    glutSetWindowTitle(title.c_str());
}

void idle() { glutPostRedisplay(); }

void keyDown(unsigned char key, int x, int y) { 
    cam.keys[key] = true; 
    if (key == 'f' || key == 'F') use_aa = !use_aa; 
}
void keyUp(unsigned char key, int x, int y) { cam.keys[key] = false; }
void specDown(int key, int x, int y) { cam.special_keys[key] = true; }
void specUp(int key, int x, int y) { cam.special_keys[key] = false; }

int main(int argc, char** argv) {
    scene.objects.push_back(Object(ShapeType::PLANE, MatType::CHECKER, Vec3(0, -0.5, 0), Vec3(0, 1, 0), Vec3(1,1,1)));
    scene.objects.push_back(Object(ShapeType::SPHERE, MatType::MIRROR, Vec3(0.0, 0.6, -3.0), 1.1, Vec3(0.9, 0.9, 0.9), 0.0));
    scene.objects.push_back(Object(ShapeType::SPHERE, MatType::GLASS, Vec3(-2.2, 0.3, -2.5), 0.8, Vec3(1.0, 1.0, 1.0), 1.5));
    scene.objects.push_back(Object(ShapeType::SPHERE, MatType::DIFFUSE, Vec3(2.2, 0.3, -2.5), 0.8, Vec3(0.9, 0.2, 0.2), 0.0));
    scene.objects.push_back(Object(ShapeType::SPHERE, MatType::MIRROR, Vec3(-1.0, -0.1, -1.0), 0.4, Vec3(1.0, 0.8, 0.2), 0.0));
    scene.objects.push_back(Object(ShapeType::SPHERE, MatType::MIRROR, Vec3(1.2, -0.2, -1.2), 0.3, Vec3(0.2, 0.8, 0.8), 0.0));

    num_threads = std::thread::hardware_concurrency();
    if(num_threads == 0) num_threads = 4;
    std::cout << "=== 실시간 레이 트레이서 가동 ===\n";
    std::cout << "[이동]: W, A, S, D\n";
    std::cout << "[위/아래]: Q, E\n";
    std::cout << "[시점 회전]: 방향키 (상하좌우)\n";
    std::cout << "[안티앨리어싱(AA) On/Off]: F 키\n";

    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB);
    glutInitWindowSize(W, H);
    glutCreateWindow("Real-time C++ Raytracer");

    glutDisplayFunc(display);
    glutIdleFunc(idle);
    glutKeyboardFunc(keyDown);
    glutKeyboardUpFunc(keyUp);
    glutSpecialFunc(specDown);
    glutSpecialUpFunc(specUp);
    
    glutIgnoreKeyRepeat(1);

    last_time = glutGet(GLUT_ELAPSED_TIME);
    glutMainLoop();
    return 0;
}