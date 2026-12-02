{-# LANGUAGE TypeApplications, ScopedTypeVariables, MultiParamTypeClasses, FlexibleInstances #-}
-- A class method selected by visible type applications, alone and under
-- `coerce` (vector's `basicLength = coerce (G.basicLength @MV.MVector @a)`).
module Main where

import Data.Coerce

class Sized v a where
  measure :: v a -> Int

newtype Box a = Box [a]

instance Sized Box a where
  measure (Box xs) = length xs

newtype Wrap a = Wrap (Box a)

instance Sized Wrap a where
  measure = coerce (measure @Box @a)

main :: IO ()
main = do
  print (measure (Box "ab"))
  let f = measure @Box @Char
  print (f (Box "abc"))
  print (measure (Wrap (Box "abcd")))
