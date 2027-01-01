# What the car measures about its own motion
std_msgs/Header header
float64 speed            # m/s
float64 yaw_rate         # rad/s, left is positive
bool has_position        # GNSS is slower than the other sensors
geometry_msgs/Point position
