-- expect: error[E0040]: No instance for `Monoid Int`
main :: IO ()
main = print (mconcat [1,2 :: Int])
