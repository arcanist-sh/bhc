-- expect: error[E0040]: No instance for `Num [Char]`
import Data.Maybe
main :: IO ()
main = print (fromMaybe "x" (Just 1))
