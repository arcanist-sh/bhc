-- expect: error[E0010]: `g` is less polymorphic than its signature `a -> a`
g :: a -> a
g x = True
main :: IO ()
main = print (g 1)
