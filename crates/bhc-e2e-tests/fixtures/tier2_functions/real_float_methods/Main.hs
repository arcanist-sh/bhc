-- The rest of RealFloat: radix, digits, range, exponent, significand and
-- scaleFloat, at Double and Float.
main :: IO ()
main = do
  let d = 8.0 :: Double
      f = 1.5 :: Float
  print (floatRadix d, floatDigits d, floatRange d)
  print (floatDigits f, floatRange f)
  print (exponent d, significand d, exponent (0 :: Double))
  print (significand (-3 :: Float))
  print (scaleFloat 3 (1.5 :: Double), scaleFloat 2 f)
  print (map exponent [1.0, 2.0, 0.25 :: Double])
