-- expect: error[E0010]: `g` is less polymorphic than its signature `a -> b`
g :: a -> b
g x = x
main :: IO ()
main = print (g 1 :: Int)
