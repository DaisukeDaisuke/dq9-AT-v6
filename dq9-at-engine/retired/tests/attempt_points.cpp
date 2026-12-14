// Point reference for the Python interval extension. No ROM data required.
#include "../src/rom_geometry.hpp"
#include <iostream>
int main() {
    using namespace rom_geometry;
    Q hero{}, target{}, out{};
    int yaw;
    while (std::cin >> hero[0] >> hero[1] >> hero[2]
                    >> target[0] >> target[1] >> target[2] >> yaw) {
        Q facing = facing_q12(yaw);
        auto score = inner(facing, normalize(sub(target, hero)));
        bool valid = birth_position({}, target, hero, target == Q{}, out);
        std::cout << facing[0] << ' ' << facing[2] << ' ' << score << ' ' << valid
                  << ' ' << out[0] << ' ' << out[1] << ' ' << out[2] << '\n';
    }
}
