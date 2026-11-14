# Independent rotation angle and transition duration controls

The `rotated`, `continuous_rotation` and `synthetic_rotation` datasets
now optionally accept `rotation_angles`: a fixed vector of exactly J angles,
in degrees, specifying domain endpoint transforms. Without it, historical
severity-derived endpoints remain unchanged.

For continuous trajectory, the evaluator measures actual interpolated
rotation `angle_t=(1-w_t)*angle_from+w_t*angle_to` and normalizes its
stepwise absolute change by max(angle_domain)-min(angle_domain).
This is **angular speed**; it is not image-distribution total variation.

Example per-domain angles: `--rotation-angles 0,15,30,45,60`.

The exploratory `rotation_magnitude` plan independently crosses angular
endpoint 15/30/60/90 degrees with transition durations 0/50/200/800.
It does not alter the frozen primary permutation experiment.
