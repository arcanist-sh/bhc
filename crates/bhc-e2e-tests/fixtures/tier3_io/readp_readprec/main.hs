-- Text.ParserCombinators.ReadP and ReadPrec (BHC-BRIEF-0006 step 4b): the
-- bundled list-of-successes parsers, with base's result order, `+++`/`<++`,
-- `munch`, `gather`, `chainl1`, and ReadPrec's `prec`/`step`/`reset`;
-- ReadP's `many`/`get` win over the builtins of those names (primitive's
-- Data.Primitive.Internal.Read).
import Data.Char (isDigit)
import Text.ParserCombinators.ReadP
import qualified Text.ParserCombinators.ReadPrec as RP
import Text.ParserCombinators.ReadPrec (ReadPrec, readPrec_to_S, minPrec)

data Tag = FromListTag | FromListNTag deriving Show

lexTag :: ReadP Tag
lexTag = do
  _ <- string "fromList"
  s <- look
  case s of
    'N':c:_
      | isDigit c -> fail ""
      | otherwise -> FromListNTag <$ get
    _ -> return FromListTag

number :: ReadP Int
number = read <$> munch1 isDigit

pairP :: ReadP (Int, Int)
pairP = between (char '(') (char ')') $ do
  a <- number
  _ <- char ','
  skipSpaces
  b <- number
  return (a, b)


data E = Num Int | Neg E deriving Show

expr :: ReadPrec E
expr = num RP.+++ neg
  where
    num = RP.lift (Num . read <$> munch1 isDigit)
    neg = RP.prec 9 $ do
      _ <- RP.lift (char '-')
      Neg <$> RP.step expr

parened :: ReadPrec E
parened = do
  _ <- RP.lift (char '(')
  e <- RP.reset expr
  _ <- RP.lift (char ')')
  return e

main :: IO ()
main = do
  print (readP_to_S lexTag "fromList [1]", readP_to_S lexTag "fromListN x")
  print (readP_to_S lexTag "fromListN3")
  print (readP_to_S pairP "(1, 23) rest")
  print (readP_to_S (sepBy number (char ',') <* eof) "1,2,3")
  print (readP_to_S (many (satisfy isDigit)) "12a")
  print (readP_to_S (string "ab" <++ string "a") "abc", readP_to_S (string "ab" +++ string "a") "abc")
  print (readP_to_S (gather (munch isDigit)) "42x")
  print (readP_to_S (chainl1 number (char '-' >> return (-))) "10-3-2")
  print (readPrec_to_S expr 0 "42 rest")
  print (readPrec_to_S expr 0 "-7", readPrec_to_S expr 10 "-7")
  print (readPrec_to_S parened 11 "(-3)")
  print (readPrec_to_S (RP.lift (string "ab" >> skipSpaces) >> RP.get) minPrec "ab  c")
