-- expect: error[E0040]: No instance for `Integral Char`
main :: IO ()
main = print (even 'c')
