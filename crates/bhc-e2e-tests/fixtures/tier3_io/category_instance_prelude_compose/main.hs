module Main where
import qualified Control.Category as Cat
newtype AS a b = AS { run :: a -> b }
helper = (+ 1) . (* 2)
instance Cat.Category AS where
  id = AS (\x -> x)
  (.) = comp where comp (AS g) (AS f) = let k = g . f in AS k
main :: IO ()
main = print (run (AS (+ 1) Cat.. AS (* 2)) (3 :: Int), helper 1)
