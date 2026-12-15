-- An explicit Prelude import list with a `T (..)` item brings T's
-- constructors (or a class's methods), not every Prelude name: `null` and
-- `span` here are the imported Bag's (filepath's OsPath modules).
module Main where

import Prelude (Bool (..), IO, Int, print, (.), (<), ($))
import Bag

sizeOk :: Bag -> Bool
sizeOk b = null b

main :: IO ()
main = do
  print (null (mk []))
  let (a, b) = span (< 3) (mk [1, 2, 5])
  print (null a, null b)
