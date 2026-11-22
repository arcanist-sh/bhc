-- expect: error[E0045]: `n` is not a method of class `C`
class C a where m :: a -> Int
instance C Int where n x = 1
main :: IO ()
main = print 1
