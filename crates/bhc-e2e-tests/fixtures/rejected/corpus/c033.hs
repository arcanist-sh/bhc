-- expect: error[E0040]: No instance for `C Bool`
class C a where m :: a -> Int
main :: IO ()
main = print (m True)
