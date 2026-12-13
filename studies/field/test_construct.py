"""Check design coverage and label handling. These checks are not behavioral data."""
import unittest
from itertools import permutations

import numpy as np

from .construct import VARIANTS,bank_items,comparisons,split


class Construct(unittest.TestCase):
    def test_versions_are_distinct_in_all_eight_examples(self):
        items=bank_items("function")
        examples={(d,r) for d,r,i in items}
        self.assertEqual(len(examples),8)
        for d,r in examples:
            self.assertEqual(len({items[d,r,i] for i in VARIANTS}),3)

    def test_position_cannot_change_frozen_prediction(self):
        for order in permutations(range(3)):
            for odd in range(3):
                key=order.index(odd)+1
                expected=np.eye(3)[odd]
                np.testing.assert_array_equal(split(order,key,"one"),expected)
                np.testing.assert_array_equal(split(order,key,"pair"),-expected)
                np.testing.assert_array_equal(comparisons(split(order,key,"tie")),0)
            np.testing.assert_array_equal(comparisons(split(order,0,"tie")),0)
