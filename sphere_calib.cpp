// sphere_calib.cpp
//
// Eye-in-hand calibration for a LINE LASER PROFILER mounted on a robot flange,
// using a fixed precision sphere of known radius R.
//
// Unknowns (9 total):
//   X : sensor -> flange transform   (what we want)   [angle-axis(3) + t(3)]
//   c : sphere center in base frame   (byproduct)      [c(3)]
//
// For every measured arc point p (in the SENSOR frame, y == 0 for a line
// profiler), transformed into the base frame it must lie on the sphere:
//
//     residual = || T_b_f(i) * X * p  -  c ||  -  R
//
// T_b_f(i) is the flange pose in the base frame, reported by the controller
// (KNOWN, constant per pose). R is known (certified ball).
//
// Build (Ceres >= 2.x, Eigen):
//   g++ -O2 -std=c++17 sphere_calib.cpp -o sphere_calib \
//       $(pkg-config --cflags eigen3) -lceres -lglog
//
// ---------------------------------------------------------------------------

#include <vector>
#include <iostream>
#include <cmath>

#include <ceres/ceres.h>
#include <ceres/rotation.h>

// ---------------------------------------------------------------------------
// Data structures
// ---------------------------------------------------------------------------

// A single robot pose: flange pose in base frame, plus all arc points measured
// from that pose (in the sensor frame; for a line profiler y is structurally 0).
struct Pose {
  // Flange pose in base frame, T_b_f.  KNOWN.
  double q_bf[4];   // rotation as unit quaternion [w, x, y, z]
  double t_bf[3];   // translation (mm)

  std::vector<std::array<double, 3>> pts;  // arc points in sensor frame (mm)
};

// ---------------------------------------------------------------------------
// Residual: one per measured arc point.
//
// Parameter blocks:
//   aa  : angle-axis rotation of X (sensor -> flange)          [3]
//   tX  : translation of X                                     [3]
//   c   : sphere center in base frame                          [3]
//
// R and the (known) flange pose are baked into the functor as constants.
// ---------------------------------------------------------------------------
struct SphereResidual {
  SphereResidual(const std::array<double, 3>& p_sensor,
                 const double* q_bf, const double* t_bf,
                 double radius)
      : p_{p_sensor[0], p_sensor[1], p_sensor[2]},
        R_(radius) {
    for (int i = 0; i < 4; ++i) q_bf_[i] = q_bf[i];
    for (int i = 0; i < 3; ++i) t_bf_[i] = t_bf[i];
  }

  template <typename T>
  bool operator()(const T* const aa,   // angle-axis of X
                  const T* const tX,   // translation of X
                  const T* const c,    // sphere center
                  T* residual) const {
    // 1) sensor -> flange:  pf = R_X * p + tX
    T p[3] = {T(p_[0]), T(p_[1]), T(p_[2])};
    T pf[3];
    ceres::AngleAxisRotatePoint(aa, p, pf);
    pf[0] += tX[0];
    pf[1] += tX[1];
    pf[2] += tX[2];

    // 2) flange -> base:  pb = R_bf * pf + t_bf   (known, constant pose)
    T q_bf[4] = {T(q_bf_[0]), T(q_bf_[1]), T(q_bf_[2]), T(q_bf_[3])};
    T pb[3];
    ceres::QuaternionRotatePoint(q_bf, pf, pb);
    pb[0] += T(t_bf_[0]);
    pb[1] += T(t_bf_[1]);
    pb[2] += T(t_bf_[2]);

    // 3) distance to center minus radius
    T dx = pb[0] - c[0];
    T dy = pb[1] - c[1];
    T dz = pb[2] - c[2];
    residual[0] = ceres::sqrt(dx * dx + dy * dy + dz * dz) - T(R_);
    return true;
  }

  static ceres::CostFunction* Create(const std::array<double, 3>& p_sensor,
                                     const double* q_bf, const double* t_bf,
                                     double radius) {
    return new ceres::AutoDiffCostFunction<SphereResidual, 1, 3, 3, 3>(
        new SphereResidual(p_sensor, q_bf, t_bf, radius));
  }

  double p_[3];
  double q_bf_[4];
  double t_bf_[3];
  double R_;
};

// ---------------------------------------------------------------------------
// Solve
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
  google::InitGoogleLogging(argv[0]);

  const double R = 20.0;  // known ball radius (mm) -- use your certificate value

  // -------------------------------------------------------------------------
  // TODO: fill `poses` from your data.
  //   - q_bf / t_bf: read the FLANGE pose off the KRC (null tool!) at each stop
  //   - pts:         arc points from the profiler, already segmented to the ball
  // -------------------------------------------------------------------------
  std::vector<Pose> poses;
  // poses = LoadYourData();

  if (poses.empty()) {
    std::cerr << "No poses loaded -- fill `poses` (see LoadYourData TODO).\n";
    return 1;
  }

  // -------------------------------------------------------------------------
  // Initial guess -- MUST be roughly right (esp. rotation) to land in the
  // correct basin. Read these off the mounting CAD / bracket drawing.
  // -------------------------------------------------------------------------
  double aa[3] = {0.0, 0.0, 0.0};       // angle-axis of X (sensor->flange)
  double tX[3] = {0.0, 0.0, 80.0};      // e.g. sensor ~80 mm out along flange Z

  // Seed the center from the data: transform pose 0's points with the initial
  // X and average -- a forgiving start for c.
  double c[3] = {0.0, 0.0, 0.0};
  {
    const Pose& p0 = poses.front();
    double acc[3] = {0, 0, 0};
    for (const auto& p : p0.pts) {
      double pf[3];
      ceres::AngleAxisRotatePoint(aa, p.data(), pf);
      pf[0] += tX[0]; pf[1] += tX[1]; pf[2] += tX[2];
      double pb[3];
      ceres::QuaternionRotatePoint(p0.q_bf, pf, pb);
      pb[0] += p0.t_bf[0]; pb[1] += p0.t_bf[1]; pb[2] += p0.t_bf[2];
      acc[0] += pb[0]; acc[1] += pb[1]; acc[2] += pb[2];
    }
    const double n = static_cast<double>(p0.pts.size());
    c[0] = acc[0] / n; c[1] = acc[1] / n; c[2] = acc[2] / n;
  }

  // -------------------------------------------------------------------------
  // Build the problem: one residual per arc point.
  // -------------------------------------------------------------------------
  ceres::Problem problem;
  int n_res = 0;
  for (const auto& pose : poses) {
    for (const auto& p : pose.pts) {
      ceres::CostFunction* cost =
          SphereResidual::Create(p, pose.q_bf, pose.t_bf, R);
      // Robust loss rejects arc-segmentation outliers (~1 sensor-noise sigma).
      problem.AddResidualBlock(cost, new ceres::HuberLoss(0.05), aa, tX, c);
      ++n_res;
    }
  }
  std::cout << "Residuals: " << n_res << " over " << poses.size() << " poses\n";

  // -------------------------------------------------------------------------
  // Solve.
  // -------------------------------------------------------------------------
  ceres::Solver::Options options;
  options.linear_solver_type = ceres::DENSE_QR;   // tiny problem (9 params)
  options.minimizer_progress_to_stdout = true;
  options.max_num_iterations = 200;

  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
  std::cout << summary.BriefReport() << "\n";

  // -------------------------------------------------------------------------
  // Report result. Convert angle-axis -> rotation matrix / quaternion for use.
  // -------------------------------------------------------------------------
  double q_X[4];
  ceres::AngleAxisToQuaternion(aa, q_X);   // [w, x, y, z]

  const double rms =
      std::sqrt(2.0 * summary.final_cost / std::max(1, n_res));

  std::cout << "\n=== Calibration result (X: sensor -> flange) ===\n";
  std::cout << "  rotation (quat wxyz): " << q_X[0] << ", " << q_X[1] << ", "
            << q_X[2] << ", " << q_X[3] << "\n";
  std::cout << "  translation (mm)    : " << tX[0] << ", " << tX[1] << ", "
            << tX[2] << "\n";
  std::cout << "  sphere center (base): " << c[0] << ", " << c[1] << ", "
            << c[2] << "\n";
  std::cout << "  RMS residual (mm)   : " << rms << "\n";
  std::cout << "  (expect RMS near your sensor noise; large => wrong basin, "
               "reseed the initial guess)\n";

  return 0;
}
