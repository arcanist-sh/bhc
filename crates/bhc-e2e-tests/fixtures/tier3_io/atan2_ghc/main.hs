-- atan2 by GHC's RealFloat definition, not the C library's: they differ
-- in the last digit of atan2 1 2 and at infinities and signed zeros.
main :: IO ()
main = mapM_ print [ atan2 y x | y <- vs, x <- vs ]
  where vs = [0, -0.0, 1, -1, 2.5, 1/0, -1/0 :: Double]
