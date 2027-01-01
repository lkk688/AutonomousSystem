# What the car should do next. Header stamp: time of the objects it is based on.
std_msgs/Header header
geometry_msgs/Point[] path
float64 acceleration     # m/s^2, now
float64 speed            # m/s, to reach by following that acceleration
bool stop                # emergency: brake, see reason
string reason
