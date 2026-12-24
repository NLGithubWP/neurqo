SELECT COUNT(*) FROM badges as b, users as u WHERE b.UserId= u.Id AND u.Reputation>=101 AND u.Reputation<=101 AND u.UpVotes>=160;
