#include <ecn_manip/robot_init.h>

using namespace std;
using namespace ecn;

int main(int argc, char ** argv)
{
    // initialize robot class and get DOF's
    const auto robot{initRobot(argc, argv, 100)};
    const unsigned n{robot->getDofs()};

    // robot properties - max velocity and acceleration
    const auto vMax{robot->vMax()};
    const auto aMax{robot->aMax()};

    // main variables
    vpColVector q(n);               // joint position
    vpPoseVector p;                 // operational pose
    vpColVector qCommand(n);        // joint position setpoint
    vpColVector vCommand(n);        // joint velocity setpoint

    vpMatrix J;
    vpHomogeneousMatrix M;          // current pose
    vpHomogeneousMatrix M0, Md, Mi; // previous, final and current desired poses
    vpPoseVector pd;                // desired pose
    vpColVector v;                  // desired operational velocity

    // TODO declare other variables if needed
    vpColVector q0(n), qf(n);        // joint position setpoint for initial and final poses
    double t0, tf;

    // main control loop
    while(robot->ok())
    {

        // current time [s]
        const auto t{robot->time()};

        // update desired pose if has changed
        if(robot->newRef())
        {
            Md = robot->Md();
            M0 = robot->M0();
            pd.buildFrom(Md);
            // starting time of this motion [s]
            t0 = t;
        }

        // get current joint positions
        q = robot->jointPosition();
        cout << "Current joint position : " << q.t() << endl;

        // Direct Geometry for end-effector
        M = robot->fMe(q);  // matrix form
        p.buildFrom(M);     // translation + angle-axis form

        if(robot->mode() == ControlMode::POSITION_MANUAL)
        {
            // just check the Direct Geometric Model
            // TODO: fill the fMw function
            robot->checkPose(M);
        }


        else if(robot->mode() == ControlMode::VELOCITY_MANUAL)
        {
            // follow a given operational velocity
            v = robot->guiVelocityScrew();

            // TODO: fill the fJw function
            // TODO: compute vCommand
            auto ef_rot_matrix = M.getRotationMatrix();
            vpMatrix ef_velocity(6,6);
            ecn::putAt(ef_velocity, ef_rot_matrix,0,0);
            ecn::putAt(ef_velocity,ef_rot_matrix,3,3);
            ef_velocity = ef_velocity * v;

            auto jacob_pseud_inv = robot->fJe(q).pseudoInverse();
            vCommand = jacob_pseud_inv * v;
            robot->setJointVelocity(vCommand);
        }


        else if(robot->mode() == ControlMode::DIRECT_P2P)
        {
            // find the Inverse Geometry to reach Md
            // TODO: fill the inverseGeometry function
            qf = robot->inverseGeometry(Md, q);
            robot->setJointPosition(qf);
        }




        else if(robot->mode() == ControlMode::POLYNOM_P2P)
        {
            // reach Md with polynomial joint trajectory
            // use q0 (initial position), qf (final), aMax and vMax

            // if reference has changed, compute new tf
            double max_tf = 0.0;
            if(robot->newRef())
            {
                double t0 = robot->time();
                q0 = robot->inverseGeometry(M0, q);
                qf = robot->inverseGeometry(Md, q);
                max_tf = 0;
                for(int i=0;i<qf.size();i++){
                    double dq = abs(qf[i]-q0[i]);
                    double tfv = 1.875*dq/vMax[i];
                    double tfa = sqrt(10/sqrt(3)*dq/aMax[i]);
                    double tf = max(tfv,tfa);
                    if(tf>max_tf) max_tf=tf;
                }
            }

            vpColVector qc = vpColVector(vMax.size());
            const double dt = robot->time() - t0;
            double p = 1.0;
            if(tf > 0 && tf <= max_tf){
                const auto tao = dt/tf;
                p=3*pow(tao,2) - 2*pow(tao,3);
            }
            qCommand = q0 + p*(qf-q0);
            robot->setJointPosition(qCommand);
        }


        else if(robot->mode() == ControlMode::STRAIGHT_LINE_P2P)
        {
            // TODO: compute qCommand from M0, Md, t, t0 and tf
            // use robot->intermediaryPose to build poses between M0 and Md
            cout << "Straight line" << endl;
            double tf =1.0;
            if(robot->newRef()){
                t0 = robot->time();
                M0=robot->fMe(q);
            }
            double t = robot->time();
            double alpha = 1.0;
            if(t-t0<tf){
                double tao = (t-t0)/tf;
                double alpha = tao;
            }
            auto Mc = robot->intermediaryPose(M0,Md,alpha);
            qCommand = robot->inverseGeometry(Mc,q);

            robot->setJointPosition(qCommand);
        }


        else if(robot->mode() == ControlMode::VELOCITY_P2P)
        {
            // go to Md using operational velocity
            // TODO: compute joint velocity command
            cout << "Velocity" << endl;
            const auto Me = Md.inverse()* M;
            p.buildFrom(Me);
            auto t = p.getTranslationVector();
            vpColVector tu = p.getThetaUVector();
            auto v = -robot->lambda()*Md.getRotationMatrix()*t;
            auto w = -robot->lambda()*M.getRotationMatrix()*tu;
            vpColVector velocities(6);
            velocities.insert(0,v);
            velocities.insert(3,w);

            auto vCommand = robot->fJe(q).pseudoInverse()*velocities;

            robot->setJointVelocity(vCommand);
        }


    }
}
