import Data.Char (isDigit, isSpace)
import Control.Applicative

newtype Parser a = Parser { runParser :: String -> Maybe (a, String) }

instance Functor Parser where
  fmap f (Parser p) = Parser $ \s -> case p s of
    Nothing -> Nothing
    Just (a, rest) -> Just (f a, rest)

instance Applicative Parser where
  pure x = Parser $ \s -> Just (x, s)
  Parser pf <*> Parser pa = Parser $ \s -> case pf s of
    Nothing -> Nothing
    Just (f, rest) -> case pa rest of
      Nothing -> Nothing
      Just (a, rest') -> Just (f a, rest')

instance Monad Parser where
  Parser p >>= f = Parser $ \s -> case p s of
    Nothing -> Nothing
    Just (a, rest) -> runParser (f a) rest

instance Alternative Parser where
  empty = Parser (const Nothing)
  Parser p <|> Parser q = Parser $ \s -> maybe (q s) Just (p s)

satisfy :: (Char -> Bool) -> Parser Char
satisfy f = Parser $ \s -> case s of
  (c:cs) | f c -> Just (c, cs)
  _ -> Nothing

char :: Char -> Parser Char
char c = satisfy (== c)

spaces :: Parser ()
spaces = () <$ many (satisfy isSpace)

token :: Parser a -> Parser a
token p = p <* spaces

number :: Parser Int
number = token (read <$> some (satisfy isDigit))

symbol :: Char -> Parser Char
symbol = token . char

expr, term, factor :: Parser Int
expr = do
  t <- term
  rest t
  where rest acc = (do _ <- symbol '+'; t <- term; rest (acc + t))
               <|> (do _ <- symbol '-'; t <- term; rest (acc - t))
               <|> pure acc
term = do
  f <- factor
  rest f
  where rest acc = (do _ <- symbol '*'; f <- factor; rest (acc * f)) <|> pure acc
factor = number <|> (symbol '(' *> expr <* symbol ')')

signed :: Parser Int
signed = do
  sign <- optional (char '-')
  n <- number
  return (case sign of
    Just _ -> negate n
    Nothing -> n)

main :: IO ()
main = do
  print (runParser expr "1 + 2 * 3")
  print (runParser expr "(1 + 2) * 3 - 4")
  print (fst <$> runParser expr "2 * (3 + 4) * 5")
  print (runParser (many (char 'a')) "aaab")
  print (runParser signed "-42", runParser signed "7")
  print (runParser (traverse char "ab") "abc")
  print (runParser (sequenceA [number, number]) "1 2 3")
