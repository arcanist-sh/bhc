-- expect: error[E0040]: No instance for `Real Bool`
main :: IO ()
main = print (realToFrac True :: Double)
