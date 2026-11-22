-- expect: error[E0040]: No instance for `Monoid Int`
main :: IO ()
main = print (mempty :: Int)
