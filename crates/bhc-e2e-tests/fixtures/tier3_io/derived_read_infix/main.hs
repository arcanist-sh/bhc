module Main where
import Text.Read (readMaybe)
infixl 6 :+
infixl 7 :*
infixr 5 `Pl`
data A = Int :+ Int deriving (Show, Read, Eq)
data B = A :* A | (:-) Int Int | Z deriving (Show, Read, Eq)
data Q = Int `Pl` Q | N Int | Q `Def` Int deriving (Show, Read, Eq)
data E = L Int | E :@ E deriving (Show, Read, Eq)
data R = R { f :: A, g :: Maybe B } deriving (Show, Read, Eq)
main :: IO ()
main = do
  let b = (1 :+ 2) :* (3 :+ (-4))
  print b
  print (read (show b) :: B)
  print (5 :- 6, Just (5 :- (-6)))
  print (read "(:-) 5 6" :: B)
  print (1 `Pl` (2 `Pl` N 3))
  print (read (show (1 `Pl` (2 `Pl` N 3))) :: Q)
  print (N 1 `Def` 2)
  print (L 1 :@ L 2 :@ L 3)
  print (read "(L 1 :@ L 2) :@ L 3" :: E)
  print (readMaybe "L 1 :@ L 2 :@ L 3" :: Maybe E)
  print (readMaybe "1 :+ 2 :* 3 :+ 4" :: Maybe B)
  print (R { f = 1 :+ 2, g = Just b })
  print (read (show (R { f = 1 :+ 2, g = Just b })) :: R)
  print (reads "1 :+ 2 rest" :: [(A, String)])
  putStrLn (showsPrec 6 (1 `Pl` N 2) "")
