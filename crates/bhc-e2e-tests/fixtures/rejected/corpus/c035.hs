-- expect: error[E0045]: `m` in `instance C Int` does not have the type the class gives it: type mismatch: expected `Int`, found `Bool`
class C a where m :: a -> Int
instance C Int where m x = True
main :: IO ()
main = print (m (1::Int))
