{-# LANGUAGE MagicHash #-}
-- The ReadPrec stack (Text.Read.Lex, GHC.Read's combinators, Read1's
-- ReadPrec methods), Read dictionaries at type variables, showList as a
-- ShowS, coerce, comparison primops and GHC.Generics' unboxed fields.
module Main where

import Data.Coerce (coerce)
import GHC.Exts (Int (I#), isTrue#, (<#))
import GHC.Generics (U1 (..), UChar (..))
import GHC.Read (list)
import Lib
import Re
import Text.Read (Lexeme (..), ReadPrec, lexP, prec)

newtype Age = Age Int
  deriving Show

lessThan :: Int -> Int -> Bool
lessThan (I# a) (I# b) = isTrue# (a <# b)

main :: IO ()
main = do
  print (readAll "42" :: [Int])
  print (readAll " True" :: [Bool])
  print (readAll "2.5" :: [Double])
  print (readAll "Just 'c'" :: [Maybe Char])
  print (readPrec_to_S (readPair :: ReadPrec (Pair Int)) 0 "(Pair (-3) False) rest")
  print (readPrec_to_S (list readPair :: ReadPrec [Pair Int]) 0 "[Pair 1 True, Pair 2 False]")
  print (map fst (readPrec_to_S lexP 0 "'a' \"s\""))
  print (map fst (readPrec_to_S lexP 0 "-> foo"))
  print (readPrec_to_S (prec 10 (return 'x') :: ReadPrec Char) 0 "")
  print (readPrec_to_S (readPrec1 :: ReadPrec (Maybe Int)) 0 "Just 7")
  print (fst (head (readsPrec1 0 "Nothing" :: [(Maybe Int, String)])))
  putStrLn (showAll [Age 1, Age 2])
  putStrLn (showList "abc" "")
  print (coerce [Age 3] :: [Int])
  print (lessThan 1 2, lessThan 2 1)
  print (UChar 'q' == UChar 'q', U1 == (U1 :: U1 ()))
