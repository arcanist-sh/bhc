-- expect: error[E0001]: type mismatch: expected `Char`, found `[Char]`
import Data.Char
main :: IO ()
main = print (toUpper "a")
