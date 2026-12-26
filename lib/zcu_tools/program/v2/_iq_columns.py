"""Column indices and tensor layouts for accumulated IQ features."""

import numpy as np

ONE_COLUMN = 0
I_COLUMN = 1
Q_COLUMN = 2
I2_COLUMN = 3
IQ_COLUMN = 4
Q2_COLUMN = 5
I3_COLUMN = 6
I2Q_COLUMN = 7
IQ2_COLUMN = 8
Q3_COLUMN = 9

QUADRATIC_IQ_WIDTH = Q2_COLUMN + 1
CUBIC_IQ_WIDTH = Q3_COLUMN + 1
SECOND = np.array([[I2_COLUMN, IQ_COLUMN], [IQ_COLUMN, Q2_COLUMN]], dtype=np.intp)
THIRD = np.array(
    [
        [[I3_COLUMN, I2Q_COLUMN], [I2Q_COLUMN, IQ2_COLUMN]],
        [[I2Q_COLUMN, IQ2_COLUMN], [IQ2_COLUMN, Q3_COLUMN]],
    ],
    dtype=np.intp,
)
