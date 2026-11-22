-- expect: error[E0040]: No instance for `C Char`
class C a where m :: a -> Int
instance C Int where m x = x
main :: IO ()
main = print (m 'c')
